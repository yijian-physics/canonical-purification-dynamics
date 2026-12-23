"""Optional post-hoc refinement of the a posteriori radius by trace duality."""

import numpy as np
from . import coupled


def difference(a, b):
    assert len(a) == len(b)
    y = []
    for i, (x, z) in enumerate(zip(a, b)):
        if i == 0:
            t = np.concatenate((x, -z), axis=2)
        elif i + 1 == len(a):
            t = np.concatenate((x, z), axis=0)
        else:
            t = np.zeros((len(x) + len(z), 10, x.shape[2] + z.shape[2]), complex)
            t[: len(x), :, : x.shape[2]] = x
            t[len(x) :, :, x.shape[2] :] = z
        y.append(t)
    return y


def next_env(left, x):
    return np.linalg.qr((left @ x.reshape(len(x), -1)).reshape(-1, x.shape[2]), mode="r")


def weighted(x, w):
    a = x.copy()
    a[:, :9, :] = (w[:3, :3] @ x[:, :9, :].reshape(len(x), 3, -1)).reshape(len(x), 9, -1)
    a[:, 9, :] = w[3, 3] * x[:, 9, :]
    return a


def improve(z, ridge):
    # M_ij after tracing out all columns, the left/right rails, and other sites
    m = np.zeros((4, 4), complex)
    x = z[:, :9, :].reshape(len(z), 3, -1).transpose(1, 0, 2).reshape(3, -1)
    m[:3, :3] = x @ x.conj().T
    m[3, 3] = np.linalg.norm(z[:, 9, :]) ** 2
    e, u = np.linalg.eigh(m[:3, :3])
    p = np.sqrt(np.maximum(0.0, [*e, m[3, 3].real]))
    p = (1 - ridge) * p / p.sum() + ridge / 4
    w = np.zeros((4, 4), complex)
    w[:3, :3] = (u / np.sqrt(p[:3])) @ u.conj().T
    w[3, 3] = p[3] ** -0.5
    return w


def trace_upper(x, sweeps=2, ridge=0.03):
    """Upper bound ||E||_1 <= ||(product G_j)^(-1/2) E||_F for tr G_j=1."""
    ws = [2 * np.eye(4) for _ in x]
    unit = np.ones((1, 1))
    for _ in range(sweeps):
        right = [unit]
        for a, w in zip(x[:0:-1], ws[:0:-1]):
            right.append(next_env(right[-1], weighted(a, w).transpose(2, 1, 0)))
        left = unit
        for i, a in enumerate(x):
            center = (left @ a.reshape(len(a), -1)).reshape(len(left), 10, -1) @ right.pop().T
            ws[i] = improve(center, ridge)
            left = next_env(left, weighted(a, ws[i]))
    return np.linalg.norm(left)


def refine(t):
    a, info = coupled.taylor(8, t, budget=1.0e-13, tol=1.0e-14)
    model = coupled.Observer(t, exponent=0.5)
    y = model.prediction(model.pattern(8), 2, 2, 1.0e-8)
    model.clear()
    z = coupled.truncate(y, 1.0e-10, ceiling=20)[0]
    w = coupled.fit(8, t, 0.25, 1.0e-5, 1.0e-6)
    sign = coupled.chain_distance(z, coupled.square(w))
    err, loss = coupled.truncate(difference(a, coupled.square(z)), 1.0e-13, ceiling=96)
    weighted_bound = trace_upper(err)
    radius = (
        np.sqrt(256 * (info["tail"] + info["rounding"] + loss) + weighted_bound)
        + (1 + np.sqrt(2)) * sign
    )
    return z, dict(**info, weighted=weighted_bound, cut=loss, sign=sign, radius=radius)


def endpoint(cache, cap, index=-1):
    from . import basis, prefix
    from ...adaptive_spatial_siip.crossing import rss
    from time import perf_counter

    path = cache / str(cap)
    row = prefix.read(path / "steps.csv")[index]
    with np.load(path / f"y{row['i']}.npz") as data:
        t = float(data["t"])
        y = [data[f"arr_{j}"] for j in range(17)]
    assert t == float(row["t"]) and prefix.digest([(t, y)]) == row["digest"]
    assert int(row["cap"]) == cap and 0.04 < t <= 0.2
    tick = perf_counter()
    z, info = refine(t)
    raw = coupled.chain_distance(y, basis.embed(z))
    hi = raw + info["radius"] + prefix.GUARD
    lo = raw - info["radius"] - prefix.GUARD
    return dict(
        cap=cap,
        i=row["i"],
        t=t,
        digest=row["digest"],
        raw=raw,
        **info,
        guard=prefix.GUARD,
        upper=hi,
        lower=lo,
        outcome="pass" if hi < 0.01 else ("loss" if lo >= 0.01 else "inconclusive"),
        elapsed=perf_counter() - tick,
        rss=rss(),
    )


def audit(path=None):
    from . import prefix
    from .schmidt import DATA

    rows = prefix.read(path or DATA / "endpoints.csv")
    assert [int(r["cap"]) for r in rows][:2] == [8, 16]
    assert all(int(v["cap"]) == 8 and int(v["i"]) > int(rows[0]["i"]) for v in rows[2:])
    for r in rows:
        assert int(r["i"]) > 0 and len(r["digest"]) == 64 and float(r["guard"]) == prefix.GUARD
        _, k, d = coupled.degree(8, float(r["t"]), 1.0e-13)
        assert k == int(r["degree"]) and abs(float(r["tail"]) - d) < 1.0e-15
        assert all(0.0 <= float(r[key]) for key in ("rounding", "cut", "sign", "weighted", "raw"))
        err = 256 * (d + float(r["rounding"]) + float(r["cut"])) + float(r["weighted"])
        radius = np.sqrt(err) + (1.0 + np.sqrt(2.0)) * float(r["sign"])
        assert abs(radius - float(r["radius"])) < 1.0e-14
        hi = float(r["raw"]) + radius + prefix.GUARD
        lo = float(r["raw"]) - radius - prefix.GUARD
        assert abs(hi - float(r["upper"])) < 1.0e-13 and abs(lo - float(r["lower"])) < 1.0e-13
        assert r["outcome"] == ("pass" if hi < 0.01 else ("loss" if lo >= 0.01 else "inconclusive"))
        print("Weighted endpoint", r["cap"], r["t"], lo, hi, r["outcome"])


if __name__ == "__main__":
    from pathlib import Path
    import argparse
    from .schmidt import DATA
    from ...adaptive_spatial_siip.crossing import save

    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    p.add_argument("--extra", type=Path)
    p.add_argument("--out", type=Path, default=DATA / "endpoints.csv")
    args = p.parse_args()
    if args.cache is not None:
        from . import prefix

        history = prefix.read(args.cache / "8" / "steps.csv")
        i = next(j for j, x in enumerate(history) if float(x["t"]) >= 0.1)
        save(args.out, [endpoint(args.cache, 8, i), endpoint(args.cache, 16)])
        if len(history) > i + 1 and args.extra is None:
            args.extra = args.cache
    if args.extra is not None:
        from . import prefix

        rows = prefix.read(args.out)
        history = prefix.read(args.extra / "8" / "steps.csv")
        i = int(rows[0]["i"])
        assert history[i]["digest"] == rows[0]["digest"] and len(rows) == 2
        save(args.out, [*rows, *(endpoint(args.extra, 8, j) for j in range(i + 1, len(history)))])
    audit(args.out)
