"""Select a gate radius from a local preview of the current signed amplitude."""

import argparse
from collections import Counter
from time import perf_counter, process_time
import numpy as np
from scipy.special import entr
from ..compact_siip.ring_study import rss_mib
from ..local_lift_comparison.ring import cyclic_order
from .lift import rotations, apply_rotations, event
from .study import clocks, write
from .locality import references
from .trajectory import DenseControl


def preview(p, k, r, hl, hr, metric, h):
    """Joint axes are collar-left, buffer-left, S, buffer-right, collar-right."""
    d = 1 << r
    table = (
        p.reshape(1 << hl, d, 8, d, 1 << hr)
        .transpose(1, 2, 3, 0, 4)
        .reshape(d, 8, d, -1)
    )
    new = np.einsum("uv,lvrc->lurc", k, table)
    m = table.sum(axis=3)
    if metric == "loss":
        # B,Q and B,Q,C masses are conserved and cancel in the two CMIs.
        delta = (
            entr(m).sum()
            - entr(new.sum(axis=3)).sum()
            - entr(table).sum()
            + entr(new).sum()
        )
        return float(np.sqrt(max(0.0, h * delta)))
    if metric != "residual":
        raise ValueError("unknown collar metric")
    gate = rotations(m, k, r, r)
    x = np.sqrt(table).reshape(1, 8 * d * d, -1)
    return float(
        np.linalg.norm(
            apply_rotations(x, gate, r, r).reshape(table.shape)
            - np.sqrt(np.maximum(new, 0))
        )
    )


def choose(n, center, h, alpha, limit, tolerance, metric, marginal):
    k = event(alpha, h)
    for r in range(limit):
        width = 3 + 2 * r
        hl = min(1, n - width)
        hr = min(1, n - width - hl)
        start = (center - 1 - r - hl) % n
        p = marginal(start, width + hl + hr)
        score = preview(p, k, r, hl, hr, metric, h)
        if score <= tolerance * h:
            return r
    return limit


def run(
    n,
    alpha,
    prep,
    cap,
    limit,
    tolerance,
    metric,
    dt=0.125,
    horizon=8.0,
    backend="dense",
    layout="natural",
    policy="gate",
):
    if limit < 0 or 3 + 2 * limit > n or tolerance < 0:
        raise ValueError("invalid gate limits")
    tick, cpu = perf_counter(), process_time()
    if backend == "tensor":
        from .tensor import ConditionalRing

        state = ConditionalRing(n, cap, prep, layout)

        def marginal(start, width):
            return state.marginal(start, width)
    else:
        state = DenseControl(n, prep)

        def marginal(start, width):
            a = cyclic_order(state.x, start, n).reshape(1 << width, -1)
            return np.einsum("ij,ij->i", a, a)

    counts = Counter()
    times = list(clocks(horizon, dt))
    saved = []
    for i, t in enumerate(times):
        if i:
            h = (t - times[i - 1]) / 2
            if policy == "sweep":
                # Translations by two sites preserve both initial preparations.
                # The first sweep uses the maximum window while rank opens.
                radius = (
                    [limit, limit]
                    if i == 1
                    else [
                        choose(n, j, h, alpha, limit, tolerance, metric, marginal)
                        for j in (0, 1)
                    ]
                )
            for center in [*range(n), *reversed(range(n))]:
                r = (
                    radius[center % 2]
                    if policy == "sweep"
                    else choose(n, center, h, alpha, limit, tolerance, metric, marginal)
                )
                counts[r] += 1
                if backend == "tensor":
                    state.update(center, h, alpha, r)
                else:
                    start = (center - 1 - r) % n
                    width = 3 + 2 * r
                    a = cyclic_order(state.x, start, n).reshape(1, 1 << width, -1)
                    gate = rotations(
                        np.einsum("asb,asb->s", a, a), event(alpha, h), r, r
                    )
                    state.x = cyclic_order(apply_rotations(a, gate, r, r), -start, n)
        if backend == "tensor":
            saved.append(
                (state.order, [a.copy() for a in state.tensors], state.bond_dimension())
            )
        else:
            saved.append(state.x.copy())
    elapsed, cpus, rss = perf_counter() - tick, process_time() - cpu, rss_mib()
    tick = perf_counter()
    rows = []
    for t, x, p in zip(times, saved, references(n, alpha, prep, times)):
        bond = None
        if backend == "tensor":
            state.order, state.tensors, bond = x
            x = state.dense()
        rows.append(dict(t=t, signed=float(np.linalg.norm(x - np.sqrt(p))), bond=bond))
    s = dict(
        method="adaptive",
        backend=backend,
        layout=layout if backend == "tensor" else None,
        alpha=alpha,
        prep=prep,
        n=n,
        cap=cap if backend == "tensor" else None,
        left=limit,
        right=limit,
        radius_counts=dict(counts),
        policy=policy,
        metric=metric,
        tolerance=tolerance,
        mean_radius=sum(r * v for r, v in counts.items()) / sum(counts.values()),
        dt=dt,
        horizon=horizon,
        reached=times[-1],
        steps=len(times) - 1,
        actions=sum(counts.values()),
        wall_s=elapsed,
        cpu_s=cpus,
        rss_mib=rss,
        peak=max(r["signed"] for r in rows),
        observer_s=perf_counter() - tick,
    )
    key = f"adaptive_{backend}_{prep}_n{n}_a{alpha:g}_b{limit}_{metric}_tau{tolerance:g}_c{cap}_dt{dt:g}_t{horizon:g}"
    if backend == "tensor" and layout != "natural":
        key += "_" + layout
    if policy != "gate":
        key += "_" + policy
    write(key, s, rows)
    print(key, s["peak"], s["mean_radius"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("n", type=int)
    p.add_argument("alpha", type=float)
    p.add_argument("prep", choices=["uniform", "pairs"])
    p.add_argument("cap", type=int)
    p.add_argument("limit", type=int)
    p.add_argument("tolerance", type=float)
    p.add_argument("metric", choices=["residual", "loss"])
    p.add_argument("--dt", type=float, default=0.125)
    p.add_argument("--horizon", type=float, default=8)
    p.add_argument("--backend", choices=["dense", "tensor"], default="dense")
    p.add_argument("--policy", choices=["gate", "sweep"], default="gate")
    p.add_argument(
        "--layout", choices=["natural", "moving", "folded"], default="natural"
    )
    run(**vars(p.parse_args()))
