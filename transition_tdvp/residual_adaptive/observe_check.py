"""Regenerate independent targets and verify the archived evidence without solver calls."""

import os
import sys

import numpy as np

from ..adaptive_bond_scaling.design import (
    DATA,
    HERE,
    design,
    hash_obj,
    read,
    ref,
    roots,
    save,
    sha,
)
from ..multilayer_scaling.driven import WIDTHS, matrix
from ..noncommuting_drive.protocol import THREADS
from .observe import (
    _gain,
    _history,
    _path,
    _spins,
    _standard,
    held_loss,
    loss,
    metrics,
    observe,
    z,
)
from .observe_large import _clusters
from .observe_table import tables
from .transfer import transfer

CASES = {
    **{f"{n}{c}{s}": 5 for n in (9, 11, 13) for c in "bd" for s in ("weak", "half")},
    **{f"{n}b{s}": 5 for n in (19, 31, 47, 63) for s in ("weak", "half")},
    **{
        f"9{c}{s}": depth
        for c in "bd"
        for s, depth in (
            ("half", 75),
            ("uniform", 100),
            ("forty", 5),
            ("zero", 5),
            ("merged", 5),
            ("split", 5),
        )
    },
}
ARCHIVE = HERE / "data" / "refs"
RESULT = DATA / "observe_checks.json"


def _archive(case, depth):
    fresh = read(ref(case))
    oldpath = ARCHIVE / ref(case).name
    old = read(oldpath)
    assert fresh["D"] == depth and fresh["observer"] == old["observer"]
    for doc in (old, fresh):
        n, v, p, events = design(case, doc["D"])
        assert [doc[k] for k in ("n", "v", "p")] == [n, v, p]
        assert doc["schedule"] == hash_obj(events) and len(doc["rows"]) == len(events)
        for e, r in zip(events, doc["rows"]):
            assert all(r[k] == x for k, x in e.items() if k != "U")
    common = min(len(fresh["rows"]), len(old["rows"]))
    keys = ["omitted", *(f"L{w}" for w in WIDTHS)]
    worst = max(abs(a[k] - b[k]) for a, b in zip(fresh["rows"], old["rows"]) for k in keys)
    assert worst < 1e-9
    check = _history(case)
    assert check["schedule"] == fresh["schedule"] and len(check["rows"]) == 1 + len(fresh["rows"])
    assert check["rows"][0]["z_signal"] < 1e-12
    for i, r in enumerate(fresh["rows"], 1):
        observed = check["rows"][i]
        full = observed["z"]
        control = observed["z_omitted"]
        assert len(full) == len(control) == n
        assert abs(np.linalg.norm(np.subtract(full, control)) - observed["z_signal"]) < 1e-12
        assert max(map(abs, full + control)) < 1 + 1e-12
        for key, val in _standard(n, r).items():
            assert abs(observed["loss"][key] - val) < check["radius"]
        if r["op"] == "bath":
            j = r["j"]
            if n <= 11:
                assert set(observed["loss"]) == {
                    f"{l},{w}"
                    for w in range(3, n + 1)
                    for l in range(max(0, j + 3 - w), min(j, n - w) + 1)
                }
                assert loss(case, i, 0, n)[0] == 0.0
            assert min(observed["loss"].values()) >= -check["radius"]
    return {
        "archived": sha(oldpath),
        "fresh": sha(ref(case)),
        "observables": sha(_path(case)),
        "common": common,
        "max_common_gap": worst,
        "max_standard_gap": check["standard_gap"],
    }


def _summarize(case, depth):
    doc = read(ref(case))
    events = design(case, depth)[-1]
    n = len(events)
    assert events == design(case, doc["D"])[-1][:n]
    rows = doc["rows"][:n]
    baths = [r for r in rows if r["op"] == "bath"]
    kicks = [r for r in rows if r["op"] == "kick"]
    out = {
        "case": case,
        "D": depth,
        "events": n,
        "baths": len(baths),
        "omitted": rows[-1]["omitted"],
        "z_signal": _history(case)["rows"][n]["z_signal"],
    }
    out["small"] = all(r[f"L{w}"] + r[f"e{w}"] <= 1e-4 for w in (4, 6) for r in baths)
    for w in (4, 6):
        key = f"L{w}"
        out[key] = {
            "max_bath": max(r[key] for r in baths),
            "strong_sweeps": sorted({r["layer"] for r in baths if r[key] >= 0.1}),
            "min_signed_kick": min(r[key] for r in kicks),
            "max_signed_kick": max(r[key] for r in kicks),
        }
    return out


def _matched(c, with_roots):
    m = f"9{c}merged"
    s = f"9{c}split"
    a, b = read(ref(m)), read(ref(s))
    i = 0
    maxdiff = gap = 0.0
    for j, r in enumerate(a["rows"], 1):
        bath = r["op"] == "bath"
        count = 16 if bath else 1
        group = b["rows"][i : i + count]
        i += count
        q = group[-1]
        assert all((u["op"], u["j"], u["layer"]) == (r["op"], r["j"], r["layer"]) for u in group)
        for w in WIDTHS:
            key = f"L{w}"
            total = sum(u[key] for u in group)
            maxdiff = max(maxdiff, abs(total - r[key]))
            if bath:
                maxdiff = max(maxdiff, abs(total - q[f"group_{key}"]))
        maxdiff = max(maxdiff, abs(r["omitted"] - q["omitted"]))
        if with_roots:
            gap = max(
                gap,
                float(
                    np.linalg.norm(np.load(roots(m) / f"{j}.npy") - np.load(roots(s) / f"{i}.npy"))
                ),
            )
    assert i == len(b["rows"]) and maxdiff < 1e-8 and gap < 2 * a["radius"]
    return {"max_loss_or_omission_gap": maxdiff, "root_gap": gap if with_roots else None}


def _root_check(case):
    """Direct Z check against stored roots, including one full physical MPO per cluster run."""
    from ..adaptive_bond_scaling.clusters import get, pool

    doc = read(ref(case))
    n = doc["n"]
    end = len(doc["rows"])
    if doc["observer"] == "clusters":
        keys = pool(case)
        assert len(keys) == end + 1
        err = metrics(case, end, [get(k) for k in keys[-1]])["z_error"]
        assert err < 2 * np.sqrt(n) * doc["radius"]
        return err
    q = np.arange(1 << (n - 1))
    even = np.sort(q ^ (q << 1))
    worst = 0
    for i in (0, 1, end // 2, end):
        y = np.load(roots(case) / f"{i}.npy", mmap_mode="r")
        diag = np.einsum("ij,ij->i", y.real, y.real, dtype=float) + np.einsum(
            "ij,ij->i", y.imag, y.imag, dtype=float
        )
        worst = max(
            worst, float(np.linalg.norm(_spins(n, even, diag) - _history(case)["rows"][i]["z"]))
        )
    assert worst < (5e-7 if n == 13 else 1e-11)
    return worst


def _wide_window_test(rng):
    """Compare the entropy gain identity with four direct physical entropies, off center."""
    from ..cmi_loss_lift.s120 import reduced
    from ..dynamical_markov.reference import entropy
    from ..multilayer_scaling.driven_test import full_map

    n = 9
    x = np.arange(1 << (n - 1))
    even = np.sort(x ^ (x << 1))
    ix = np.ix_(even, even)
    u = rng.standard_normal((len(x), 17)) + 1j * rng.standard_normal((len(x), 17))
    a = np.zeros((1 << n, 1 << n), complex)
    a[ix] = (u @ u.conj().T) / np.linalg.norm(u) ** 2
    b = full_map(a, n, 4, 0.13)
    pair = {4, 6}
    bc = sorted(set(range(n)) - pair)
    h0, h1 = entropy(a), entropy(b)

    def direct(y, h, sites):
        return (
            entropy(reduced(y, n, sites))
            + entropy(reduced(y, n, bc))
            - entropy(reduced(y, n, sorted(set(sites) - pair)))
            - h
        )

    for left, w in [(0, 7), (2, 7), (1, 8)]:
        sites = range(left, left + w)
        value = h1 - h0 - _gain(a[ix], b[ix], n, left, w)
        assert abs(value - (direct(a, h0, sites) - direct(b, h1, sites))) < 1e-11


def _tests():
    # Complex, unnormalized and non-Hermitian. The test detects transpose and normalization errors.
    rng = np.random.default_rng(1701)
    bonds = [1, 3, 4, 4, 2, 1]

    def core(a, b):
        return (rng.standard_normal((a, 4, b)) + 1j * rng.standard_normal((a, 4, b))) / 3

    mpo = [core(a, b) for a, b in zip(bonds, bonds[1:])]
    y = matrix(mpo)
    rho = y @ y.conj().T
    expected = [
        np.trace(
            rho @ np.kron(np.eye(1 << i), np.kron(np.diag([1, -1]), np.eye(1 << (4 - i))))
        ).real
        for i in range(5)
    ]
    assert max(np.linalg.norm(np.subtract(z(tensor), expected)) for tensor in (mpo, y)) < 1e-11
    _wide_window_test(rng)
    # Five sweeps, nonzero and fully twirled baths. Compare physical and block observers.
    for case in ("9bweak", "9bhalf"):
        events = design(case, 5)[-1]
        a = _clusters(read(ref(case)), events)
        b = _history(case)["rows"]
        assert (
            max(np.linalg.norm(x[k] - t[k]) for x, t in zip(a, b) for k in ("z", "z_omitted"))
            < 1e-11
        )
    y, events, ys, rows = transfer()
    assert len(rows) == len(events) == 11 and len(ys) == 12 and y.shape == (128, 128)
    assert all(r["commutator_norm"] > 1e-10 for r in rows if r["op"] == "kick")
    assert rows[-1]["omitted"] > 0.1
    for r in rows:
        if r["op"] == "bath":
            for key, value in _standard(7, r).items():
                left, width = map(int, key.split(","))
                measured, radius = held_loss(ys, r["event"], left, width)
                assert abs(measured - value) < radius
            assert held_loss(ys, r["event"], 0, 7)[0] == 0


def _rebuild():
    from ..adaptive_bond_scaling import clusters, reference, thirteen

    assert DATA != (HERE / "data").resolve(), "Set SCALE_OUT to a fresh output directory"
    assert all(os.environ[k] == "1" for k in THREADS)
    for case in ("13dhalf", "13dweak"):
        thirteen.observe(case)
    for case, depth in CASES.items():
        n = design(case, depth)[0]
        if n <= 11:
            reference.exact(case, depth)
        elif "b" in case:
            clusters.launch(case)
    for case in CASES:
        observe(case)


def run(mode):
    assert mode in ("check", "fresh", "rebuild")
    if DATA == (HERE / "data").resolve():
        raise ValueError("Set SCALE_OUT to the residual_adaptive output directory")
    if mode == "rebuild":
        _rebuild()
    fresh = mode != "check"
    _tests()
    checks = {case: _archive(case, depth) for case, depth in CASES.items()}
    grouped = {c: _matched(c, fresh) for c in "bd"}
    for case, depth in CASES.items():
        checks[case]["summaries"] = [
            _summarize(case, d) for d in sorted({depth, 5, 75} if depth >= 75 else {5})
        ]
    if fresh:
        for case in CASES:
            checks[case]["max_root_z_gap"] = _root_check(case)
        save(RESULT, {"cases": checks, "matched": grouped})
    else:
        old = read(RESULT)
        for c in "bd":
            assert old["matched"][c]["root_gap"] < 4e-7
            assert (
                grouped[c]["max_loss_or_omission_gap"]
                == old["matched"][c]["max_loss_or_omission_gap"]
            )
        assert set(checks) == set(old["cases"])
        for case, data in checks.items():
            archived = old["cases"][case]
            assert (
                archived["max_root_z_gap"]
                < 2 * np.sqrt(design(case)[0]) * read(ref(case))["radius"]
            )
            assert all(archived[k] == v for k, v in data.items()), case
    tables(write=fresh)
    print(
        "Reference checks passed",
        len(checks),
        "maximum common gap",
        max(d["max_common_gap"] for d in checks.values()),
    )


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "check")
