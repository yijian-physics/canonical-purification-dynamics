"""Score the signed conditional-lift trajectory against a continuous-time ring."""

import argparse
from time import perf_counter, process_time
import numpy as np
from ..compact_siip.ring_study import rss_mib
from ..local_lift_comparison.ring import cyclic_order
from .lift import apply_rotations, event, rotations, widths, uniformized_event
from .schedule import centers
from .study import initial_population, clocks, physical_sweep, write
from .locality import references


class DenseControl:
    """Untruncated finite-size control. Gate information is local feedback only."""

    def __init__(self, n, prep, halo=False):
        self.halo = halo
        self.n = n
        self.x = np.sqrt(initial_population(n, prep))
        self.gates = 0
        self.gate_cut = 0.0

    def step(self, alpha, h, buffer, order=None):
        n = self.n
        l, r = widths(buffer)
        w = l + r + 3
        if w > n:
            raise ValueError("buffer exceeds ring")
        ch = event(alpha, h / 2)
        order = range(n) if order is None else order
        for j in [*order, *reversed(order)]:
            start = (j - 1 - l) % n
            mat = cyclic_order(self.x, start, n).reshape(1, 1 << w, -1)
            marg = np.einsum("asb,asb->s", mat, mat)
            if self.halo:
                from .halo import halo_rotations

                hl = min(1, n - w)
                hr = min(1, n - w - hl)
                full = cyclic_order(self.x, start - hl, n).reshape(
                    1 << (w + hl + hr), -1
                )
                gate = halo_rotations(
                    np.einsum("ij,ij->i", full, full), ch, l, r, hl, hr
                )
            else:
                gate = rotations(marg, ch, l, r)
            val = apply_rotations(mat, gate, l, r)
            self.x = cyclic_order(val, -start, n)
            self.gates += 1


def run(
    n,
    alpha,
    prep,
    buffer,
    cap,
    dt=0.25,
    horizon=8.0,
    backend="tensor",
    layout="folded",
    split=False,
    schedule="spatial",
    clock="pade",
):
    left, right = widths(buffer)
    if left + 3 + right > n:
        raise ValueError("support exceeds ring")
    times = list(clocks(horizon, dt))
    # Collect reusable small-ring checkpoints before constructing the observer.
    tick, cpu = perf_counter(), process_time()
    if backend == "tensor":
        from .tensor import ConditionalRing

        x = ConditionalRing(
            n,
            cap,
            prep,
            layout=layout,
            clock=uniformized_event if clock == "poisson" else event,
        )
    else:
        if clock != "pade":
            raise ValueError("the Poisson backend is a tensor evolution control")
        x = DenseControl(n, prep, halo=backend == "halo")
    states = []
    previous = 0.0
    for i, t in enumerate(times):
        if t:
            h = t - previous
            if schedule == "spatial":
                x.step(alpha, h, (left, right))
            else:
                order = centers(n, i - 1, schedule)
                if backend == "tensor":
                    for center in [*order, *reversed(order)]:
                        x.update(center, h / 2, alpha, (left, right))
                else:
                    x.step(alpha, h, (left, right), order)
        if backend == "tensor":
            states.append(
                ((x.order, [a.copy() for a in x.tensors]), x.bond_dimension())
            )
        else:
            states.append((x.x.copy(), None))
        previous = t
    wall, cpu_s, rss = perf_counter() - tick, process_time() - cpu, rss_mib()
    tick = perf_counter()
    p_split = initial_population(n, prep)
    rows = []
    for i, ((state, bond), t, p) in enumerate(
        zip(states, times, references(n, alpha, prep, times))
    ):
        if backend == "tensor":
            x.order, x.tensors = state
            v = x.dense()
        else:
            v = state
        root = np.sqrt(p)
        signed = float(np.linalg.norm(v - root))
        negative = np.minimum(v, 0.0)
        row = dict(
            t=t,
            bond=bond,
            signed=signed,
            unsigned=float(np.linalg.norm(abs(v) - root)),
            gauge_distance=2 * float(np.linalg.norm(negative)),
        )
        if split:
            if i:
                p_split = physical_sweep(
                    p_split, n, alpha, t - times[i - 1], centers(n, i - 1, schedule)
                )
            root_split = np.sqrt(np.maximum(p_split, 0))
            row.update(
                split_only=float(np.linalg.norm(root_split - root)),
                lift_vs_split=float(np.linalg.norm(v - root_split)),
            )
        rows.append(row)
    summary = dict(
        method="conditional",
        backend=backend,
        layout=layout if backend == "tensor" else None,
        n=n,
        alpha=alpha,
        prep=prep,
        left=left,
        right=right,
        cap=cap if backend == "tensor" else None,
        dt=dt,
        schedule=schedule,
        split_observer=split,
        clock=clock,
        horizon=horizon,
        reached=times[-1],
        peak=max(r["signed"] for r in rows),
        peak_unsigned=max(r["unsigned"] for r in rows),
        peak_gauge=max(r["gauge_distance"] for r in rows),
        peak_bond=max(b for _, b in states) if backend == "tensor" else None,
        discarded=x.gate_cut,
        seam_discarded=getattr(x, "seam_cut", 0.0),
        actions=x.gates,
        steps=len(times) - 1,
        wall_s=wall,
        cpu_s=cpu_s,
        rss_mib=rss,
        observer_s=perf_counter() - tick,
    )
    key = (
        f"trajectory_{backend}_{prep}_n{n}_a{alpha:g}_b{left}-{right}_c{cap if backend == 'tensor' else 0}_dt{dt:g}_t{horizon:g}"
        + (f"_{layout}" if backend == "tensor" else "")
    )
    if schedule != "spatial":
        key += "_" + schedule
    if clock != "pade":
        key += "_" + clock
    write(key, summary, rows)
    print(key, summary["peak"], cpu_s, flush=True)
    return summary, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("n", type=int)
    p.add_argument("alpha", type=float)
    p.add_argument("prep", choices=["pairs", "uniform"])
    p.add_argument("buffer", type=int, nargs=2)
    p.add_argument("cap", type=int)
    p.add_argument("--dt", type=float, default=0.25)
    p.add_argument("--horizon", type=float, default=8.0)
    p.add_argument("--backend", choices=["dense", "tensor", "halo"], default="tensor")
    p.add_argument(
        "--layout",
        choices=["folded", "natural", "moving", "stream", "contracted"],
        default="folded",
    )
    p.add_argument("--split", action="store_true")
    p.add_argument("--clock", choices=["pade", "poisson"], default="pade")
    p.add_argument(
        "--schedule", choices=["spatial", "cycling", "layers"], default="spatial"
    )
    run(**vars(p.parse_args()))
