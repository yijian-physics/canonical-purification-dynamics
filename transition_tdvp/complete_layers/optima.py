"""Independent proper-window bounds on selected physical reference channels.

These offline oracles never produce a solver state or select online settings.
"""

import csv
from collections import defaultdict

import numpy as np
from scipy.linalg import eigvalsh, qr, svd

from . import lift, ref
from .common import (
    DATA,
    WORK,
    bond,
    cases,
    channel,
    file,
    load,
    matrix,
    parse,
    read,
    schedule,
)
from .prep import convert
from .spatial import apply_gate


def region(n, start, width):
    return tuple((start + j) % n for j in range(width))


def reduced(x, sites, n):
    outside = tuple(i for i in range(n) if i not in sites)
    p = sites + outside
    ordered = x.reshape((2,) * (2 * n)).transpose(*p, *(n + i for i in p))
    a = 2 ** len(sites)
    b = 2 ** len(outside)
    return np.einsum("ikjk->ij", ordered.reshape(a, b, a, b))


def entropy(x):
    s = eigvalsh(x, check_finite=False)
    assert s[0] > -2e-10
    v = s[s > 0.0]
    return float(-v @ np.log(v))


def unfold(y, sites, n):
    p = sites + tuple(i for i in range(n) if i not in sites)
    return (
        y.reshape((2,) * (2 * n))
        .transpose(*[i for j in p for i in (j, j + n)])
        .reshape(4 ** len(sites), -1)
    )


def optimum(a, b):
    """Minimize ||Ua-b|| over unitaries via thin orthonormal coordinates."""
    if a.shape[0] > a.shape[1]:
        # Independent thin QR frames leave a unitary from one frame into the other.
        a = qr(a, mode="r", check_finite=False)[0][: a.shape[1]]
        b = qr(b, mode="r", check_finite=False)[0][: b.shape[1]]
    u, _, v = svd(b @ a.conj().T, full_matrices=False, check_finite=False)
    return float(np.linalg.norm((u @ v) @ a - b))


def fixed(arity, w, before):
    return (w, before) in (((3, 1), (5, 2)) if arity == 1 else ((4, 1), (5, 2), (5, 1)))


def predict(n, sites, f, pre_rho, window, before):
    """Fit the same thin polar directly from a dense physical marginal."""
    context = region(n, window[0] - 1, len(window) + 2)
    q = reduced(pre_rho, context, n)
    w = len(window)
    gate = np.kron(
        np.kron(np.eye(2 ** (1 + before)), f), np.eye(2 ** (1 + w - before - len(sites)))
    )
    image = 0.75 * q + 0.25 * gate @ q @ gate.conj().T
    local = tuple(range(1, 1 + w))
    return lift.train(unfold(lift.root(q), local, w + 2), unfold(lift.root(image), local, w + 2))


def fitted(n, sites, f, pre_rho, window, before, cores, conversion, x, y, tol):
    """Reproduce the local target from an exact marginal, then replay MPO splitting."""
    after, info = predict(n, sites, f, pre_rho, window, before)
    proposal = after(x)
    exact = float(np.linalg.norm(proposal - y))
    z, meta = apply_gate(cores, window, after, tol)
    compressed = unfold(matrix(z), window, n)
    displacement = float(np.linalg.norm(compressed - proposal))
    assert displacement <= conversion + meta["movement_bound"] + 1e-10
    return {
        "fit": info["fit"],
        "pre": exact,
        "post": float(np.linalg.norm(compressed - y)),
        "compression": displacement,
        "chi": bond(z),
        "unitarity": info["unitarity"],
        "conversion": conversion,
        "swaps": meta["swaps"],
        "swap_discard": meta["swap_discard"],
    }


def positions(c, events, tol):
    model, n, J, eta = parse(c)
    a = 1 if model == "A" else 2
    f = channel(model)
    refs = read(ref.record(c))["rows"]
    y0 = ref.target(c, 0)
    rho = y0 @ y0.conj().T
    for m, (layer, sites) in enumerate(schedule(n, a), 1):
        if m > max(events):
            break
        j = sites[0]
        incoming = rho
        rho = ref.channel(model, n, j, rho)
        if m not in events:
            continue
        # Recompute only selected square roots in double precision to avoid feeding
        # float32 archival storage noise through the fit's tiny regularizer.
        x = lift.root(incoming)
        y = lift.root(rho)
        assert all(
            np.linalg.norm(z - ref.target(c, k)) < refs[k]["radius"]
            for z, k in ((x, m - 1), (y, m))
        )
        cores = convert(x, 1.0e-10)
        conversion = float(np.linalg.norm(matrix(cores) - x))
        assert conversion < 2e-10
        gain = refs[m]["gain"]
        controls = ref.windows(model, n, j)
        for w in range(a, n):
            for before in range(w - a + 1):
                W = region(n, j - before, w)
                assert W[before : before + a] == sites
                L = gain - entropy(reduced(rho, W, n)) + entropy(reduced(incoming, W, n))
                assert L > -1e-9
                for key, V in controls.items():
                    if W == V:
                        assert abs(L - refs[m][key]) < 1e-9
                r, s = unfold(x, W, n), unfold(y, W, n)
                opt = optimum(r, s)
                extra = (
                    fitted(n, sites, f, incoming, W, before, cores, conversion, r, s, tol)
                    if fixed(a, w, before)
                    else {}
                )
                if extra:
                    assert opt <= extra["pre"] + refs[m - 1]["radius"] + refs[m]["radius"]
                yield dict(
                    case=c,
                    model=model,
                    n=n,
                    J=J,
                    eta=eta,
                    p=0.25,
                    layer=layer,
                    m=m,
                    j=j,
                    width=w,
                    before=before,
                    after=w - a - before,
                    left=W[0],
                    omitted=(W[0] - 1) % n if w == n - 1 else "",
                    L=L,
                    optimum=opt,
                    radius=refs[m - 1]["radius"] + refs[m]["radius"],
                    **extra,
                )
        print("Compared", c, m, "layer", layer, flush=True)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "case",
        "model",
        "n",
        "J",
        "eta",
        "p",
        "layer",
        "m",
        "j",
        "width",
        "before",
        "after",
        "left",
        "omitted",
        "L",
        "optimum",
        "radius",
        "fit",
        "pre",
        "post",
        "compression",
        "chi",
        "unitarity",
        "conversion",
        "swaps",
        "swap_discard",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def primary(c):
    model, n, _, _ = parse(c)
    count = n if model == "A" else n // 2
    return {1, 1 + 5 * count, 1 + 19 * count}


def generate(c, tol=0.0007, extra=()):
    table = WORK / "optima" / (c + ".csv")
    write(table, positions(c, set(extra) | primary(c), tol))


def combine():
    rows = []
    for n in (8, 10):
        for c in cases(n):
            with (WORK / "optima" / (c + ".csv")).open() as f:
                rows.extend(csv.DictReader(f))
    write(DATA / "optima.csv", rows)


# Additional failures and endpoints chosen offline from the fixed-policy runs.
EXTRA = {"B8-10": (60, 80), "B10-10": (92, 100)}


def fold(z, window, n):
    sites = window + tuple(i for i in range(n) if i not in window)
    order = [i for j in sites for i in (j, j + n)]
    return z.reshape((2,) * (2 * n)).transpose(*np.argsort(order)).reshape(2**n, -1)


PILOT = "B8-10"
WIDTHS = {"L": (4, 1), "W": (5, 2), "R": (5, 1)}


def pilot():
    """Compare dense connected trajectories with and without MPO compression.

    The extra twenty layers are an offline test of the layer-count convention.
    No trajectory ever takes a reference-derived step.
    """
    n = 8
    f = channel("B")
    x = ref.target(PILOT, 0)
    rho = x @ x.conj().T
    cores = load(file(PILOT))
    fields = [
        "case",
        "policy",
        "width",
        "before",
        "m",
        "layer",
        "j",
        "exact",
        "unitarity",
        "prepared",
        "split_pre",
        "split_post",
        "compression",
        "path_gap",
    ]
    paths = {key: {"exact": x, "prepared": matrix(cores), "split": cores} for key in WIDTHS}
    observed = read(ref.record(PILOT))["rows"]
    rows = []
    for m, (layer, A) in enumerate(schedule(n, 2, 40), 1):
        rho = ref.channel("B", n, A[0], rho)
        expected = lift.root(rho)
        if layer <= 20:
            assert np.linalg.norm(expected - ref.target(PILOT, m)) < observed[m]["radius"]
        for k, (w, b) in WIDTHS.items():
            W = region(n, A[0] - b, w)
            path = paths[k]
            row = {
                "case": PILOT,
                "policy": k,
                "width": w,
                "before": b,
                "m": m,
                "layer": layer,
                "j": A[0],
            }
            for arm in ("exact", "prepared", "split") if layer <= 20 else ("exact",):
                y = matrix(path[arm]) if arm == "split" else path[arm]
                g, info = predict(n, A, f, y @ y.conj().T, W, b)
                z = fold(g(unfold(y, W, n)), W, n)
                assert abs(np.linalg.norm(z) - 1) < 2e-12
                err = float(np.linalg.norm(z - expected))
                if arm == "split":
                    path[arm], meta = apply_gate(path[arm], W, g, 0.0007)
                    state = matrix(path[arm])
                    row.update(
                        split_pre=err,
                        split_post=float(np.linalg.norm(state - expected)),
                        compression=float(np.linalg.norm(state - z)),
                        path_gap=float(np.linalg.norm(state - path["prepared"])),
                    )
                    assert row["compression"] <= meta["movement_bound"] + 1e-10
                else:
                    path[arm] = z
                    row[arm] = err
                row["unitarity"] = max(row.get("unitarity", 0), info["unitarity"])
            rows.append(row)
    with (DATA / "pilot.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_pilot():
    with (DATA / "pilot.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 480
    for k, (w, b) in WIDTHS.items():
        selected = [row for row in rows if row["policy"] == k]
        assert len(selected) == 160
        score = DATA / "scores" / f"{PILOT}-{k}-1.json.gz"
        comparison = read(score)["states"][2:] if score.is_file() else None
        for m, (layer, A) in enumerate(schedule(8, 2, 40), 1):
            r = selected[m - 1]
            assert r["case"] == PILOT
            assert tuple(int(r[f]) for f in ("m", "layer", "j", "width", "before")) == (
                m,
                layer,
                A[0],
                w,
                b,
            )
            assert 0 <= float(r["unitarity"]) < 1e-10 and 0 <= float(r["exact"]) <= 2
            assert bool(r["prepared"]) == (m <= 80)
            if m <= 80:
                pre, post, comp, gap, prep = map(
                    float,
                    (
                        r[f]
                        for f in ("split_pre", "split_post", "compression", "path_gap", "prepared")
                    ),
                )
                assert abs(post - pre) <= comp + 1e-10 and abs(post - prep) <= gap + 1e-10
                if m == 1:
                    assert abs(prep - pre) < 1e-10
                if comparison is not None:
                    actual = comparison[m - 1]
                    assert actual["m"] == m
                    assert max(abs(actual["pre"] - pre), abs(actual["raw"] - post)) < 2e-5
        print(
            "Pilot peaks",
            k,
            *(max(float(r[f]) for r in selected[:80]) for f in ("exact", "prepared", "split_post")),
            max(float(r["exact"]) for r in selected),
        )


def check():
    check_pilot()
    # Validate both direct and QR-compressed polar reductions against the trace norm.
    rng = np.random.default_rng(13981)
    for shape in ((4, 15), (8, 8), (35, 5)):
        a, b = (rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(2))
        direct = (
            np.linalg.norm(a) ** 2
            + np.linalg.norm(b) ** 2
            - 2 * sum(np.linalg.svd(b @ a.conj().T, compute_uv=False))
        )
        assert abs(optimum(a, b) ** 2 - direct) < 1.0e-9
    grouped = defaultdict(list)
    with (DATA / "optima.csv").open() as f:
        for row in csv.DictReader(f):
            grouped[row["case"], int(row["m"])].append(row)
    expected = {(c, m) for c in cases(8) + cases(10) for m in primary(c) | set(EXTRA.get(c, ()))}
    assert set(grouped) == expected
    nfits = 0
    for (c, m), rows in grouped.items():
        model, n, J, eta = parse(c)
        a = 1 if model == "A" else 2
        layer, active = schedule(n, a)[m - 1]
        j = active[0]
        controls = ref.windows(model, n, j)
        refs = read(ref.record(c))["rows"]
        label = {(int(z["width"]), int(z["before"])): z for z in rows}
        assert len(label) == len(rows) and set(label) == {
            (w, l) for w in range(a, n) for l in range(w - a + 1)
        }
        assert {int(r["omitted"]) for r in rows if r["omitted"]} == set(range(n)) - set(active)
        for (w, l), r in label.items():
            W = region(n, j - l, w)
            assert (
                int(r["n"]) == n
                and r["model"] == model
                and float(r["J"]) == J
                and float(r["eta"]) == eta
            )
            assert int(r["layer"]) == layer and int(r["j"]) == j and int(r["left"]) == W[0]
            assert float(r["p"]) == 0.25 and int(r["after"]) == w - a - l
            assert r["omitted"] == (str((W[0] - 1) % n) if w == n - 1 else "")
            loss, opt = float(r["L"]), float(r["optimum"])
            assert loss >= -1e-9 and 0 <= opt <= 2 and opt**2 <= max(0, loss) + 2e-9
            assert float(r["radius"]) == refs[m - 1]["radius"] + refs[m]["radius"]
            for tag, V in controls.items():
                if W == V:
                    assert abs(loss - refs[m][tag]) < 1e-9
            if w < n - 1:
                for x in (l, l + 1):
                    nxt = label[w + 1, x]
                    assert float(nxt["optimum"]) <= opt + float(r["radius"])
                    assert float(nxt["L"]) <= loss + 1e-9
            assert bool(r["pre"]) == fixed(a, w, l)
            if r["pre"]:
                nfits += 1
                pre, post = float(r["pre"]), float(r["post"])
                assert (
                    pre + float(r["radius"]) >= opt
                    and abs(pre - post) <= float(r["compression"]) + 1.0e-10
                )
                assert float(r["unitarity"]) < 1.0e-10 and float(r["conversion"]) < 2.0e-10
                assert 0 <= float(r["swap_discard"]) <= 0.0007**2 + 1.0e-12
    print(
        "Polar checks",
        len(grouped),
        "maps",
        sum(map(len, grouped.values())),
        "placements",
        nfits,
        "exact-input fits",
    )


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    if args == ["check"]:
        check()
    elif args == ["pilot"]:
        pilot()
        check_pilot()
    elif args == ["combine"]:
        combine()
        check()
    else:
        for c in args or cases(8) + cases(10):
            generate(c, extra=EXTRA.get(c, ()))
        if not args:
            pilot()
            combine()
            check()
