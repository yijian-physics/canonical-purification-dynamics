"""Produce physical MPO trajectories without access to the reference modules."""

from time import perf_counter
import numpy as np
from ..compact_siip.blocks import FullCore, ProductSum, Separable
from ..loss_siip.integrate import evolve
from ..loss_siip.study import EXTENDED
from .model import TIMES, X, terms, spin, opening

POLICY = EXTENDED
EXPOSURE = 9.0


def propagate(y, source, times, cfg=POLICY, cutoff=1.0e-5):
    tick = perf_counter()
    chart = FullCore(y, source, cutoff)
    setup = perf_counter() - tick
    logs = [(times[0], 0.0, 0, 0)]
    states, w = evolve(chart, times, cfg, record=lambda *r: logs.append(r))
    w.update(
        setup=w["setup"] + setup,
        discard=chart.discarded,
        solve=chart.solve,
        rhs=chart.rhs,
        mindim=chart.dim_min,
    )
    return [(t, chart.unpack(x), *info[1:]) for (t, x), info in zip(states, logs)], w


def mainpath(n, V, cfg=POLICY, h=0.001, end=1.2, cutoff=1.0e-5):
    tick = perf_counter()
    H, L = terms(n, V)
    y = opening(n, H, L, h)
    op = perf_counter() - tick
    tick = perf_counter()
    source = ProductSum(sum(c * spin(n, p) for c, p in H), [np.sqrt(g) * spin(n, p) for g, p in L])
    setup = perf_counter() - tick
    ts = sorted(
        set(
            [h]
            + [t for t in TIMES + [np.log((n - 1) / 2) / 0.6, 2.0, 4.0, 6.0] if h < t < end]
            + [end]
        )
    )
    traj, w = propagate(y, source, ts, cfg, cutoff)
    w.update(opening=op, setup=w["setup"] + setup)
    return traj, w


def mixed(y, n, t, cfg=POLICY, exposure=EXPOSURE, cutoff=1.0e-5):
    """Independent copy at t. Return stages including post-unitary points."""
    r = 2 * np.exp(-t) - 1
    limit = exposure if abs(r) < 1.0e-14 else -0.5 * np.log(abs(r))
    traj, works = [], []
    for i in range(0, n - 1, 2):
        tick = perf_counter()
        jump = spin(n, {i: X, i + 2: X})
        source = ProductSum(None, [jump])
        setup = perf_counter() - tick
        part, w = propagate(y, source, [0.0, limit], cfg, cutoff)
        w["setup"] += setup
        w["unitary"] = 0.0
        for u, y, elapsed, calls, retries in part[1:]:
            traj.append((i, u, False, y, elapsed, calls, retries))
        if r < -1.0e-14:
            tick = perf_counter()
            y = jump @ y @ jump.getH()
            w["unitary"] = perf_counter() - tick
            traj.append((i, limit, True, y, elapsed + w["unitary"], calls, retries))
        works.append(w)
    return traj, works


def joined(y1, y2, U1, U2, h=0.001, cfg=POLICY):
    """Build a short dissipator Krylov basis from products of supplied roots."""
    tick = perf_counter()
    actions = [
        (1.0, [lambda a: U1 @ a @ U1.getH(), lambda a: U2 @ a @ U2.getH()]),
        (-1.0, [lambda a: a, lambda a: a]),
    ]
    model = Separable.from_product([y1, y2], actions)
    setup = perf_counter() - tick
    tick = perf_counter()
    if h:
        model.open(h)
    op = perf_counter() - tick
    states, w = evolve(model, [h, 0.125], cfg)
    w.update(opening=op, setup=setup + w["setup"])
    return [(u, model.B @ z) for u, z in states], model.words, w
