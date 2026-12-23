"""Repeated solver clocks and a small interacting stress test of fixed rank."""

import argparse

import numpy as np

from .model import TIMES, terms
from .spatial_crossing import GUARD, OUT, RUNS, run, save, site, summary


def replay(n, mode, trial):
    from .model import X
    from .spatial_reference import chain_distance, prefix_root

    cfg = RUNS[mode]
    data = run(n, cfg)
    times = summary(n, cfg, data)
    path, layers = data
    errs = []
    for t, y, _, _ in path:
        errs.append(chain_distance(site.physical(y), prefix_root(n, t)))
        if t in layers:
            z = y.copy()
            for k, (i, hist, flip, *_) in enumerate(layers[t]):
                z[i] = hist[-1][1]
                if flip:
                    z = site.conjugate(z, {2 * k: X, 2 * k + 2: X})
            errs.append(chain_distance(site.physical(z), prefix_root(n, t, n // 2)))
    assert max(errs) + GUARD < 0.01
    return dict(mode=mode, trial=trial, endpoint_peak=max(errs), **times)


def time_runs():
    rows = []
    for trial in (1, 2):
        sizes = [17, 33, 65]
        for n in sizes if trial == 1 else sizes[::-1]:
            for mode in ("fast", "standard") if trial == 1 else ("standard", "fast"):
                row = replay(n, mode, trial)
                rows.append(row)
                print(n, mode, trial, row["total_s"], flush=True)
                save(OUT / "timing.csv", rows)


def stress():
    # Complete a predeclared early-time interval for each opening, independently
    # of observer errors. The reference is used only after integration.
    from .reference import rho, root
    from .spatial_residual import relative_residual

    rows = []
    n = 5
    H, L = terms(n, 0.5)
    cfg = RUNS["standard"]
    for tol, stop in [(1.0e-11, 0.0014), (cfg.prune, 0.2)]:
        t = cfg.opening
        y = site.opening([[1.0, 0.0]] * n, H, L, t, cfg.cap, tol)
        path = [(t, y)]
        for end in sorted(set([stop] + [v for v in TIMES if t < v < stop])):
            while t < end:
                h = min(cfg.growth * t, cfg.step, end - t)
                y = site.step(y, h, H, L, [])
                t = end if t + h >= end - 1.0e-14 else t + h
                path.append((t, y))
        for t, y in path:
            z = site.physical(y)
            mat = z[0]
            for a in z[1:]:
                mat = np.tensordot(mat, a, axes=([-1], [0]))
            axes = list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2))
            mat = mat.reshape((2,) * (2 * n)).transpose(axes).reshape(2**n, 2**n)
            stats = []
            v = site.field(y, H, L, stats)
            rows.append(
                dict(
                    n=n,
                    V=0.5,
                    prune=tol,
                    t=t,
                    error=np.linalg.norm(mat - root(rho(n, 0.5, t))),
                    bond=max(a.shape[-1] for a in y),
                    leak=stats[0][0],
                    projected=stats[0][1],
                    ambient=relative_residual(y, v, H, L),
                )
            )
    save(OUT / "interaction.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["time", "stress"])
    if parser.parse_args().task == "time":
        time_runs()
    else:
        stress()
