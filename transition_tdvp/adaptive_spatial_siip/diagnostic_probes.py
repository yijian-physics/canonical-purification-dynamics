"""Frozen-state ablations. Probes never alter a stored path."""

from time import perf_counter

import numpy as np

from ..compact_siip import site
from ..compact_siip.real_action import RealAction
from ..compact_siip.source import FactorizedSource
from ..dynamical_markov.model import TC, TIMES, Frozen, generator, opening, terms
from ..dynamical_markov.spatial_crossing import RUNS, save
from ..general_offcritical.solver import solve
from ..loss_siip.integrate import evolve
from ..loss_siip.study import EXTENDED
from ..pump_scaling.kernels import make_space
from ..unified_siip.solver import SolverConfig
from .diagnostic import OUT
from .diagnostic_metric import diagonal
from .diagnostic_residual import insertions, local, physical, train


def timings(y, v, gen):
    tick = perf_counter()
    small = local(y, v, gen)
    mid = perf_counter()
    ambient = physical(y, v, gen)
    end = perf_counter()
    assert small["local_abs"] <= ambient["full_abs"] + 1.0e-10
    return dict(**small, **ambient, local_s=mid - tick, full_s=end - mid)


def run_solve(y, gen, floor, cap):
    tick = perf_counter()
    x = train(y)
    z = make_space(x)
    apply = RealAction(z, x)
    b = FactorizedSource(gen)(x, z)
    built = perf_counter()
    if floor:
        diag = diagonal(z, x)
        scale = 1 / np.sqrt(np.maximum(diag, floor * max(diag)))
        op = lambda v: scale * apply(scale * v)
        target = b * scale
    else:
        scale = 1.0
        op = apply
        target = b
    pre = perf_counter()
    v, info = solve(op, target, config=SolverConfig(iterations=48, rtol=1.0e-5))
    v *= scale
    elapsed = perf_counter()
    original = np.linalg.norm(apply(v) - b) / np.linalg.norm(b)
    radial = z.encode(x)
    v -= radial * (radial @ v)
    post = np.linalg.norm(apply(v) - b) / np.linalg.norm(b)
    f, rec = apply.finish(v, cap)
    end = perf_counter()
    return f.tensors, dict(
        build_s=built - tick,
        pre_s=pre - built,
        solve_s=elapsed - pre,
        post_s=end - elapsed,
        total_s=end - tick,
        calls=info["matvecs"],
        iters=info["iterations"],
        scaled=info["relative_residual"],
        original=original,
        radial=post,
        cut=rec["force_cut_relative"],
        v_bond=f.bond_dimension(),
    )


def sample(n):
    """Compare three local indicators against physical residuals at all fixed steps."""
    H, L = terms(n, 0.5)
    gen = list(generator(n, H, L))
    cfg = RUNS["standard"]
    t = cfg.opening
    y = site.opening([[1.0, 0.0]] * n, H, L, t, cfg.cap, cfg.prune)
    path = [(t, y)]
    for end in (0.01, 0.2):
        while t < end:
            h = min(cfg.growth * t, cfg.step, end - t)
            y = site.step(y, h, H, L, [])
            t = end if t + h >= end - 1.0e-14 else t + h
            path.append((t, y))
    for t, y in path:
        tick = perf_counter()
        logs = []
        pred = site.field(y, H, L, logs)
        a = site.physical(y)
        v = insertions(a, {i: site.physical([b])[0] for i, b in pred.items()})
        seconds = perf_counter() - tick
        rec = timings(a, v, gen)
        yield dict(
            n=n,
            t=t,
            method="site",
            cap=4,
            bond=4,
            local_equation=logs[0][1],
            leak=logs[0][0],
            predict_s=seconds,
            **rec,
        )
        if t in (0.001, 0.01, 0.2) or t == path[-2][0]:
            for cap in (4, 8, 16):
                z, info = run_solve(a, gen, 0.0, cap)
                yield dict(
                    n=n,
                    t=t,
                    method="coupled",
                    cap=cap,
                    bond=info["v_bond"],
                    local_equation=info["original"],
                    leak="",
                    predict_s=info["total_s"],
                    **timings(a, z, gen),
                )


def jacobi(n):
    """Frozen coupled snapshots, no exact inputs. Alternate order on each trial."""
    H, L = terms(n, 0.5)
    gen = list(generator(n, H, L))
    y0 = opening(n, H, L, 0.001)
    adapter = Frozen(y0, n, H, L)
    path, _ = evolve(adapter, TIMES, EXTENDED)
    for t, x in path:
        if t not in (0.001, 0.01, 0.2, TC, 1.2):
            continue
        for trial in range(3):
            for floor in (0.01, 0.0) if trial == 1 else (0.0, 0.01):
                y = x.tensors
                v, info = run_solve(y, gen, floor, 40)
                yield dict(
                    n=n,
                    t=t,
                    trial=trial,
                    floor=floor,
                    bond=x.bond_dimension(),
                    **info,
                    **timings(y, v, gen),
                )


def experiments():
    sampled = []
    paired = []
    for n in (5, 7):
        sampled.extend(sample(n))
        print("site", n, len(sampled), flush=True)
        save(OUT / "residual.csv", sampled)
        paired.extend(jacobi(n))
        print("jacobi", n, len(paired), flush=True)
        save(OUT / "jacobi.csv", paired)


if __name__ == "__main__":
    experiments()
