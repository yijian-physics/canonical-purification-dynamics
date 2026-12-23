"""Evolve the SWSSB amplitude alone and optionally save its final physical-site train."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from .lift import uniformized_event
from .study import clocks
from .tensor import ConditionalRing


def evolve(
    n,
    alpha,
    prep,
    left,
    right,
    cap,
    dt,
    horizon,
    layout="moving",
    seam_factor=1,
    seam_policy="fixed",
):
    """Yield (time, live signed MPS) at t=0 and after each complete symmetric step."""
    if n < 3 or min(left, right) < 0 or 3 + left + right > n or not 0 <= alpha <= 1:
        raise ValueError("invalid rate, ring or conditional window")
    x = ConditionalRing(
        n,
        cap,
        prep,
        layout,
        seam_factor=seam_factor,
        clock=uniformized_event,
        seam_policy=seam_policy,
    )
    last = 0.0
    for t in clocks(horizon, dt):
        if t > last:
            x.step(alpha, t - last, (left, right))
        yield t, x
        last = t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("alpha", type=float)
    parser.add_argument("prep", choices=("uniform", "pairs"))
    parser.add_argument("left", type=int)
    parser.add_argument("right", type=int)
    parser.add_argument("cap", type=int)
    parser.add_argument("--dt", type=float, default=0.25)
    parser.add_argument("--time", dest="horizon", type=float, default=8.0)
    parser.add_argument(
        "--layout",
        choices=("moving", "folded", "stream", "contracted", "natural"),
        default="moving",
    )
    parser.add_argument("--seam-factor", type=int, default=1)
    parser.add_argument("--seam-policy", choices=("fixed", "minimum"), default="fixed")
    parser.add_argument(
        "--out",
        type=Path,
        help="save final tensors and physical site order in an NPZ file",
    )
    args = vars(parser.parse_args())
    dest = args.pop("out")
    wall, cpu = perf_counter(), process_time()
    for steps, (t, x) in enumerate(evolve(**args)):
        pass
    info = dict(
        **args,
        reached=t,
        steps=steps,
        gates=x.gates,
        bond=x.bond_dimension(),
        gate_loss_squared=x.gate_cut,
        seam_loss_squared=x.seam_cut,
        evolution_s=perf_counter() - wall,
        cpu_s=process_time() - cpu,
    )
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as f:
            np.savez(f, *x.tensors, order=x.order, summary=json.dumps(info))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
