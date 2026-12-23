"""Failure reproduction and static capacity. Only this observer sees exact roots."""

from pathlib import Path
from time import perf_counter

import numpy as np

from ..compact_siip import site
from ..dynamical_markov.model import TIMES, baseline, terms
from ..dynamical_markov.reference import rho, root
from ..dynamical_markov.spatial_crossing import GUARD, RUNS, save
from ..dynamical_markov.spatial_residual import relative_residual

OUT = Path(__file__).with_name("diagnostics")
CAPS = (4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64)


def dense(y):
    n = len(y)
    a, *rest = site.physical(y)
    for b in rest:
        a = np.tensordot(a, b, axes=([-1], [0]))
    order = list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2))
    return a.reshape([2] * (2 * n)).transpose(order).reshape(2**n, 2**n)


def ref(n, t):
    return root(rho(n, 0.5, t))


def paired(y, n):
    axes = np.arange(2 * n).reshape(2, n).T.ravel()
    return y.reshape([2] * (2 * n)).transpose(axes).reshape([4] * n)


def tt_error(a, cap):
    """Actual signed error of left-to-right TT-SVD after normalizing."""
    left = np.ones((1, 1))
    remainder = a
    for _ in range(a.ndim - 1):
        u, s, vh = np.linalg.svd(remainder.reshape(4 * left.shape[1], -1), full_matrices=False)
        left = np.kron(left, np.eye(4)) @ u[:, :cap]
        remainder = s[:cap, None] * vh[:cap]
    approx = left @ remainder
    approx /= np.linalg.norm(approx)
    return np.linalg.norm(approx - a.reshape(approx.shape))


def static(n, times):
    for t in sorted(times):
        a = paired(ref(n, t), n)
        tails = []
        spectra = []
        for cut in range(1, n):
            s = np.linalg.svd(a.reshape(4**cut, -1), compute_uv=False)
            spectra.extend(dict(n=n, t=t, cut=cut, index=j + 1, sigma=x) for j, x in enumerate(s))
            tails.append(np.r_[np.sqrt(np.cumsum(s[::-1] ** 2))[::-1], 0.0])
        needed = max(int(np.argmax(v < 0.01)) for v in tails)
        row = dict(n=n, t=t, needed=needed)
        for k in CAPS:
            bound = max(v[min(len(v) - 1, k)] for v in tails)
            attainable = tt_error(a, k)
            assert attainable >= bound - 2.0e-12
            row[f"lower{k}"] = bound
            row[f"tt{k}"] = attainable
        yield row, spectra


def score(n, t, y, common):
    r = ref(n, t)
    eig = np.linalg.eigvalsh(0.5 * (y + y.conj().T))
    return dict(
        t=t,
        common=int(common),
        error=np.linalg.norm(y - r),
        margin=GUARD,
        drift=abs(np.linalg.norm(y) - 1),
        skew=np.linalg.norm(y - y.conj().T),
        negative=np.linalg.norm(np.minimum(eig, 0)),
    )


def single(n, split, stop):
    """Same opening and coarse steps as spatial_controls.stress, optional subdivision."""
    tick = perf_counter()
    H, L = terms(n, 0.5)
    cfg = RUNS["standard"]
    t = cfg.opening
    y = site.opening([[1.0, 0.0]] * n, H, L, t, cfg.cap, cfg.prune)
    opening = perf_counter() - tick
    path = [(t, y, True)]
    stats = []
    for end in sorted({stop} | {v for v in TIMES if t < v < stop}):
        while t < end:
            h = min(cfg.growth * t, cfg.step, end - t)
            for j in range(1, split + 1):
                y = site.step(y, h / split, H, L, stats)
                tj = t + h * j / split
                if j == split:
                    tj = end if t + h >= end - 1.0e-14 else t + h
                path.append((tj, y, j == split))
            t = tj
    elapsed = perf_counter() - tick
    key = dict(n=n, method="site", split=split)
    obs = perf_counter()
    rows = []
    for t, y, c in path:
        info = []
        v = site.field(y, H, L, info)
        absres, scale = relative_residual(y, v, H, L, norms=True)
        rows.append(
            dict(
                **key,
                **score(n, t, dense(y), c),
                bond=max(a.shape[-1] for a in y),
                leak=info[0][0],
                projected=info[0][1],
                absolute=absres,
                rhs=scale,
                ambient=absres / scale,
            )
        )
    return rows, dict(
        **key,
        seconds=elapsed,
        opening=opening,
        observer=perf_counter() - obs,
        forces=len(stats),
        solves=sum(s[2] for s in stats),
        bond=max(r["bond"] for r in rows),
        build="",
        solve="",
        compression="",
        misses="",
        retries="",
        matvecs="",
    )


def coupled(n):
    path, w = baseline(n, 0.5)
    key = dict(n=n, method="EXTENDED", split=1)
    elapsed = sum(w[k] for k in ("seconds", "opening", "setup", "init"))
    obs = perf_counter()
    rows = [
        dict(
            **key,
            **score(n, t, y, t in TIMES),
            bond="",
            leak="",
            projected="",
            absolute="",
            rhs="",
            ambient="",
        )
        for t, y, *_ in path
    ]
    return rows, dict(
        **key,
        seconds=elapsed,
        opening=w["opening"],
        observer=perf_counter() - obs,
        forces=w["forces"],
        solves=w["forces"],
        bond=w["bond"],
        build=w["build_seconds"],
        solve=w["solve_seconds"],
        compression=w["round_seconds"],
        misses=w["missed"],
        retries=w["rejects"],
        matvecs=w["matvecs"],
    )


def collect():
    allrows = []
    runs = []
    for n in (5, 7):
        variants = [(single, (n, 1, 1.2)), (coupled, (n,))]
        if n == 5:
            variants.insert(1, (single, (n, 8, 0.2)))
        for f, args in variants:
            rows, run = f(*args)
            worst = max(rows, key=lambda r: r["error"])
            first = next((r["t"] for r in rows if r["error"] + GUARD >= 0.01), "")
            run.update(
                steps=len(rows) - 1,
                peak=worst["error"],
                peak_t=worst["t"],
                first_fail=first,
                final=rows[-1]["error"],
                end=rows[-1]["t"],
            )
            print(run, flush=True)
            allrows.extend(rows)
            runs.append(run)
            save(OUT / "endpoints.csv", allrows)
            save(OUT / "runs.csv", runs)
    capacity = []
    cuts = []
    for n in (5, 7, 9):
        times = set(TIMES) | {r["t"] for r in allrows if r["n"] == n}
        for row, spectra in static(n, times):
            capacity.append(row)
            cuts.extend(spectra)
        print(n, capacity[-1], flush=True)
    save(OUT / "capacity.csv", capacity)
    save(OUT / "cuts.csv.gz", cuts)


if __name__ == "__main__":
    collect()
