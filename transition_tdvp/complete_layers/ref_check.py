"""Independent checks of the physical reference. No access to timed numerical outputs."""

import sys, csv, io, math
from functools import reduce
import numpy as np
from scipy.linalg import expm
from .ref import (
    ALLOWANCE,
    LRADIUS,
    DEPTH,
    DATA,
    counts,
    P,
    X,
    Z,
    I,
    F,
    checks,
    parse,
    record,
    target,
    read,
    windows,
    sites,
    basis,
    channel,
    marginal,
    root_stats,
    norm,
    entropy_eigs,
)
from .common import cases, schedule, channel as supplied


def embed(n, j, op):
    return reduce(np.kron, [op if i == j else I for i in range(n)])


def explicit_preparation(n, J, eta):
    x = [embed(n, j, X) for j in range(n)]
    z = [embed(n, j, Z) for j in range(n)]
    parity = reduce(np.kron, [Z] * n)
    h = -0.35 * sum(z) - J * sum(x[j] @ (x[(j + 1) % n] + 0.2 * x[(j + 2) % n]) for j in range(n))
    assert norm(h @ parity - parity @ h) == 0
    rho = (np.eye(1 << n) + eta * parity) @ expm(-h)
    return rho / rho.trace()


def trace_to(x, n, w):
    w = tuple(w)
    left = w + tuple(i for i in range(n) if i not in w)
    d = 1 << len(w)
    a = (
        x.reshape((2,) * (2 * n))
        .transpose(left + tuple(i + n for i in left))
        .reshape(d, (1 << n) // d, d, (1 << n) // d)
    )
    return np.trace(a, axis1=1, axis2=3)


def entropy(x):
    return entropy_eigs(np.linalg.eigvalsh(x))


def discrepancy(x, n, model, j, expected):
    active = sites(n, j, 1 if model == "A" else 2)
    nonactive = [i for i in range(n) if i not in active]
    h = supplied(model)
    # Direct tensor action on the physical legs, with arbitrary ordered support.
    op = np.kron(h, np.eye(1 << len(nonactive)))
    full = active + tuple(nonactive)
    order = tuple(np.argsort(full))
    op = op.reshape((2,) * (2 * n)).transpose(order + tuple(i + n for i in order)).reshape(x.shape)
    y = (1 - P) * x + P * (op @ x @ op.T)
    assert norm(channel(model, n, j, x) - y) < 1.0e-12
    a = entropy(x)
    b = entropy(y)
    bc0, bc1 = [entropy(trace_to(u, n, nonactive)) for u in (x, y)]
    assert abs(bc0 - bc1) < 1e-12
    gaps = []
    for key, w in windows(model, n, j).items():
        region = [i for i in w if i not in active]
        w0, w1 = [entropy(trace_to(u, n, w)) for u in (x, y)]
        b0, b1 = [entropy(trace_to(u, n, region)) for u in (x, y)]
        delta = (w0 + bc0 - b0 - a) - (w1 + bc1 - b1 - b)
        gaps.append(abs(delta - expected[key]))
        assert abs(delta - ((b - a) - (w1 - w0))) < 1e-12
    return y, max(gaps)


def quality(fresh):
    direct = 0.0
    gprep = 0.0
    gpost = 0.0
    for suffix in ("00", "10", "01", "11"):
        _, n, J, eta = parse("A8-" + suffix)
        rho = explicit_preparation(n, J, eta)
        for k in "AB":
            c = f"{k}8-{suffix}"
            obs = read(record(c))
            v, w = np.linalg.eigh(rho)
            root = (w * np.sqrt(v)) @ w.T
            if fresh:
                gprep = max(gprep, norm(target(c, 0) - root))
            x = rho
            for m, (_, s) in enumerate(schedule(n, 1 if k == "A" else 2), 1):
                if m in (1, 2, 8, 16, 48, 80):
                    x, gap = discrepancy(x, n, k, s[0], obs["rows"][m])
                    direct = max(direct, gap)
                    if fresh:
                        v, w = np.linalg.eigh(x)
                        diff = norm((w * np.sqrt(v)) @ w.T - target(c, m))
                        gpost = max(gpost, diff)
                        assert diff < obs["rows"][m]["radius"]
                else:
                    x = channel(k, n, s[0], x)
        # Verify the low-memory representation against both full Kraus paths.
        a = rho
        b = np.stack([a[np.ix_(z, z)] for z in basis(n)[2]])
        for _, (j, _) in schedule(n, 2, 2):
            a = channel("B", n, j, a)
            b = channel("B", n, j, b)
            for i, z in enumerate(basis(n)[2]):
                assert norm(b[i] - a[np.ix_(z, z)]) < 1e-13
        a = rho
        y0 = np.stack([root[np.ix_(z, z)] for z in basis(n)[2]])
        b = np.stack([a[np.ix_(z, z)] for z in basis(n)[2]])
        for j in range(n):
            a = channel("A", n, j, a)
            b = channel("A", n, j, b)
            ordinary, base_stats = root_stats(b, n, y0)
            reflected, check_stats = root_stats(b, n, y0, j)
            assert norm(ordinary - reflected) < 1e-12
            assert abs(base_stats["entropy"] - check_stats["entropy"]) < 1e-12
            for i, z in enumerate(basis(n)[2]):
                assert norm(b[i] - a[np.ix_(z, z)]) < 1e-13
            for w in windows("A", n, j).values():
                assert norm(marginal(b, n, w) - trace_to(a, n, w)) < 1e-13
    assert direct < 1e-11 and gprep < 1e-11
    print("Independent full-space CMI and Kraus checks, max CMI gap", direct)
    if fresh:
        print("First root discrepancy", gprep, "max sampled output discrepancy", gpost)


def residual_scale(t):
    """Sensitivity scale of the unrounded PSD root to its measured squaring residual."""
    return t["root_residual"] / math.sqrt(t["min_eigenvalue"])


def verify(c, fresh):
    k, n, J, eta = parse(c)
    rec = read(record(c))
    assert (
        rec["case"] == c
        and rec["n"] == n
        and rec["J"] == J
        and rec["eta"] == eta
        and rec["p"] == P
        and rec["model"] == k
    )
    assert rec["loss_radius"] == LRADIUS
    assert rec["checks"]["commutator_KP"] == 0 and rec["checks"]["marginal_gap"] < 1e-11
    assert rec["checks"]["initial_gap"] < 1e-10
    if k == "A":
        assert norm(supplied(k) - X) < 1e-14
        assert rec["checks"]["reverse"] < 1e-12
    else:
        assert norm(supplied(k) - F) < 1e-14
        assert rec["checks"]["reverse"] > 1e-10
    for key, value in checks(k).items():
        assert abs(value - rec["checks"][key]) < 1e-13
    d = rec["depth"]
    assert (d == DEPTH) == (rec["status"] == "complete")
    if n <= 10:
        assert d == DEPTH
    events = schedule(n, 1 if k == "A" else 2, d)
    r = rec["rows"]
    assert len(events) + 1 == len(r)
    for m, t in enumerate(r):
        assert t["m"] == m and t["trace_error"] < 1e-11 and t["hermiticity"] < 1e-11
        assert t["root_residual"] < 1e-11 and t["min_eigenvalue"] > 0
        assert residual_scale(t) < ALLOWANCE
        assert t.get("reflection_gap", 0) < 1e-11
        assert t["radius"] == ALLOWANCE + t["cast"] and t["radius"] < 3e-7
        assert abs(t["parity"] - (1 - 2 * P) ** m * r[0]["parity"]) < 1e-11
        assert t["omitted"] < 2
        if not m:
            continue
        j = events[m - 1][1][0]
        assert t["layer"] == events[m - 1][0] and t["j"] == j
        assert abs(t["entropy"] - r[m - 1]["entropy"] - t["gain"]) < 1e-13
        for key, w in windows(k, n, j).items():
            assert set(events[m - 1][1]).issubset(w)
            assert -LRADIUS <= t[key] <= t["gain"] + LRADIUS
        # Enlarging a nested window decreases loss by the mutual information
        # lost between the original window and the newly included sites.
        for a, b in (("L3", "L4"), ("L4", "L5"), ("L4", "L5r"), ("L5", "L6"), ("L5r", "L6")):
            assert t[b] - t[a] <= 2 * LRADIUS
    assert len(rec["layers"]) == d
    for ell, layer in enumerate(rec["layers"], 1):
        subset = r[layer["first"] : layer["last"] + 1]
        assert all(t["layer"] == ell for t in subset)
        assert len(subset) == (n if k == "A" else n // 2)
        for key in windows(k, n, 0):
            cat = layer[key]
            seq = [t[key] for t in subset]
            assert cat["small"] == sum(x <= 1e-4 for x in seq)
            assert cat["large"] == sum(x >= 0.1 for x in seq)
            assert cat["intermediate"] == sum(1e-4 < x < 0.1 for x in seq)
            assert cat["minimum"] == min(seq) and cat["maximum"] == max(seq)
        if k == "A" and ell in (1, 6, 10, 20):
            assert layer["effective_gap"] < 1e-11
    if fresh:
        y0 = target(c, 0)
        assert norm(y0 - target(("A" if k == "B" else "B") + c[1:], 0)) == 0.0
        for m in (1, 2, len(r) - 1):
            z = target(c, m)
            diag = np.einsum("ij,ij->i", z, z)
            assert abs(norm(z - y0) - r[m]["omitted"]) < r[m]["radius"]
            assert np.max(abs(diag @ basis(n)[0] - r[m]["z"])) < 2 * r[m]["radius"]
            assert abs(diag @ basis(n)[1] - r[m]["parity"]) < 2 * r[m]["radius"]
    return len(events)


def summary(c):
    model, n, J, eta = parse(c)
    obs = read(record(c))
    rows = obs["rows"][1:]
    key = "L5" if model == "A" else "L6"
    check = obs["checks"]
    out = dict(
        case=c,
        model=model,
        n=n,
        J=J,
        eta=eta,
        p=P,
        theta=obs["theta"],
        layers=obs["depth"],
        maps=len(rows),
        reversed_layers=check["reverse"],
        commutator_xzx=check["commutator_xzx"],
        commutator_KP=check["commutator_KP"],
        min_choi=check["choi_min"],
        trace_preserving=check["trace_preserving"],
        max_parity_error=max(r["parity_error"] for r in rows),
        initial_parity=obs["rows"][0]["parity"],
        max_root_residual=max(r["root_residual"] for r in rows),
        max_residual_scale=max(residual_scale(r) for r in obs["rows"]),
        max_radius=max(r["radius"] for r in rows),
        max_trace_error=max(r["trace_error"] for r in rows),
        min_eigenvalue=min(r["min_eigenvalue"] for r in obs["rows"]),
        marginal_gap=check["marginal_gap"],
        reflection_gap=max((r.get("reflection_gap", 0) for r in rows), default=0),
        effective_gap=max((d.get("effective_gap", 0) for d in obs["layers"]), default=0)
        if model == "A"
        else None,
        final_omission=rows[-1]["omitted"],
        primary=key,
        primary_first=rows[0][key],
        primary_max_after_first=max(r[key] for r in rows[1:]),
        primary_first_large=next((r["m"] for r in rows if r[key] >= 0.1), None),
        primary_last_large=next((r["m"] for r in reversed(rows) if r[key] >= 0.1), None),
        min_threshold_margin=min(
            abs(t[label] - cut)
            for label in windows(model, n, 0)
            for cut in (1e-4, 0.1)
            for t in rows
        ),
    )
    for label in windows(model, n, 0):
        q = counts(rows, label)
        out.update({label + "_" + k: q[k] for k in ("maximum", "small", "intermediate", "large")})
    return out


def table(write):
    rows = [summary(c) for n in (8, 10, 12) for c in cases(n)]
    s = io.StringIO()
    writer = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = DATA / "refstats.csv"
    if write:
        path.write_text(s.getvalue())
    else:
        assert path.read_text() == s.getvalue()


def main(fresh, core=False):
    count = 0
    total = 0
    for n in (8, 10) if core else (8, 10, 12):
        for c in cases(n):
            assert read(record(c))["status"] == "complete"
            total += verify(c, fresh)
            count += 1
    print("Reference checks", count, "paths,", total, "physical maps")
    if not core:
        table(fresh)
    quality(fresh)
    for mark, expected in zip(("00", "10", "01", "11"), (2.25e-7, 1.22e-5, 0.3530, 0.3748)):
        obs = read(record("B8-" + mark))
        seq = [q["L6"] for q in obs["rows"][1:]]
        assert np.isclose(expected, max(seq), rtol=0.006, atol=1e-10)
        assert sum(v >= 0.1 for v in seq) == int(mark[1])
    print("N8 width-six pilot checks passed")


if __name__ == "__main__":
    assert sys.argv[1:] in (["fresh"], ["check"], ["core"])
    main(sys.argv[1] == "fresh", sys.argv[1] == "core")
