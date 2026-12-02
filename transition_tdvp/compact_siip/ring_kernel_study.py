"""Paired SWSSB contraction timings at identical tensors and coordinates."""

import json
from pathlib import Path
from time import process_time

import numpy as np

from ..root_only_certified import ring_tt as tt
from ..root_only_certified.ring_solver import Frame
from ..scalable_siip.ring_channel import generator, relative_root
from ..scalable_siip.ring_fused import project, symmetric_square
from ..unified_siip.adaptive import Config, evolve
from .ring import Adapter, compact_generator
from .ring_action import ChargeAction
from .ring_round import rounded


def pair(before, after, repeat=5, batch=1):
    values = [[], []]
    for i in range(repeat):
        for k in (0, 1) if i % 2 == 0 else (1, 0):
            operation = (before, after)[k]
            start = process_time()
            for _ in range(batch):
                operation()
            values[k].append((process_time() - start) / batch)
    return [float(np.median(v)) for v in values]


def run(n):
    adapter = Adapter(n, 0.44)
    cfg = Config(opening=0, cap=20, max_cap=20, adaptive_bond=False, atol=8e-4)
    t, x, row = list(evolve(adapter, 0.125, cfg))[-1]
    assert t == 0.125 and row["accepted"]
    frame = Frame(x)
    scaled = relative_root(x)
    v = np.random.default_rng(621).normal(size=frame.dimension)
    before = lambda: 2 * frame.encode(frame.decode(v), scaled.a)
    compiled = ChargeAction(frame, scaled)
    after = lambda: compiled(v)
    error = np.linalg.norm(before() - after()) / np.linalg.norm(before())
    square = symmetric_square(x)
    density = rounded(square, 40)[0]
    op = generator(n, 0.44)
    small = compact_generator(n, 0.44)
    return {
        "n": n,
        "t": t,
        "root_bond": x.bond,
        "square_bond": square.bond,
        "dimension": frame.dimension,
        "relative_action_difference": error,
        "action_seconds": pair(before, after, batch=6),
        "charge_setup_seconds": pair(lambda: None, lambda: ChargeAction(frame, scaled))[
            1
        ],
        "square_round_seconds": pair(
            lambda: tt.rounded(square, 40), lambda: rounded(square, 40)
        ),
        "source_project_seconds": pair(
            lambda: project(frame, op, density), lambda: project(frame, small, density)
        ),
    }


if __name__ == "__main__":
    result = [run(n) for n in (10, 14, 20)]
    path = Path(__file__).with_name("results") / "ring_kernels.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path.read_text())
