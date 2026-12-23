"""Offline dense projected benchmark for near-null modes. No trajectory feedback."""

import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import matrix
from ..pump_scaling.kernels import make_space
from ..compact_siip import site
from ..compact_siip.adaptive import tt, Policy
from ..compact_siip.tiles import Tiled, Rails
from ..compact_siip.blocks import apply_mpo
from ..general_offcritical.solver import solve
from ..unified_siip.solver import SolverConfig
from ..dynamical_markov.model import terms, generator
from .crossing import save

OUT = Path(__file__).with_name("accuracy_data") / "filter.csv"


def inspect(h):
    p = Policy()
    H, L = terms(5, 0.5)
    x = tt(site.physical(site.opening([[1.0, 0.0]] * 5, H, L, h, cap=12)))
    g = list(generator(5, H, L))
    y = matrix(x)
    goal = apply_mpo(g, y @ y)
    tick = perf_counter()
    z = make_space(x)
    op = Tiled(z, x)
    b = op.source(Rails(g))
    setup = perf_counter() - tick
    coord = z.encode(x)
    tick = perf_counter()
    basis = np.array([matrix(z.decode(v)) for v in np.eye(z.dimension)])
    flat = basis.reshape(z.dimension, -1)
    K = (flat.conj() @ (y @ basis + basis @ y).reshape(flat.shape).T).real
    gram = np.linalg.norm(flat.conj() @ flat.T - np.eye(z.dimension))
    assert gram < 1.0e-10 and np.linalg.norm((flat.conj() @ goal.ravel()).real - b) < 1.0e-10
    w, Q = np.linalg.eigh((K + K.T) / 2)
    diagonalize = perf_counter() - tick
    for name, floor in [
        ("minres", 0.0),
        ("shift", 0.0001),
        ("filter", 1.0e-12),
        ("filter", 1.0e-9),
        ("filter", 1.0e-5),
        ("filter", 1.0e-3),
    ]:
        tick = perf_counter()
        dim = z.dimension
        if name == "filter":
            keep = w > floor * w.max()
            dim = int(keep.sum())
            v = Q[:, keep] @ ((Q[:, keep].T @ b) / w[keep])
        else:
            v, _ = solve(
                lambda u: op(u) + floor * u,
                b,
                config=SolverConfig(iterations=p.iterations, rtol=p.rtol),
            )
        dt = perf_counter() - tick
        v -= coord * (coord @ v)
        a = matrix(z.decode(v))
        yield dict(
            h=h,
            method=name,
            threshold=floor,
            dim=z.dimension,
            kept=dim,
            gram=gram,
            projected_rhs=np.linalg.norm(b),
            full_rhs=np.linalg.norm(goal),
            rel=np.linalg.norm(K @ v - b) / np.linalg.norm(b),
            physical=np.linalg.norm(y @ a + a @ y - goal) / np.linalg.norm(goal),
            norm=np.linalg.norm(a),
            setup=setup,
            control_s=diagonalize,
            solve_s=dt,
        )


def audit():
    with OUT.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    for h in [0.001, 0.0005]:
        group = [r for r in rows if float(r["h"]) == h]
        assert len(group) == 6
        assert [(r["method"], float(r["threshold"])) for r in group] == [
            ("minres", 0.0),
            ("shift", 1.0e-4),
            ("filter", 1.0e-12),
            ("filter", 1.0e-9),
            ("filter", 1.0e-5),
            ("filter", 1.0e-3),
        ]
        for r in group:
            assert float(r["gram"]) < 1.0e-10 and int(r["dim"]) >= int(r["kept"]) > 0
            assert (
                np.isfinite(float(r["norm"]))
                and 0
                <= float(r["rel"]) * float(r["projected_rhs"])
                <= float(r["physical"]) * float(r["full_rhs"]) + 1.0e-11
            )
        print("Checked projected spectral comparison for", h)


if __name__ == "__main__":
    import sys

    if "--run" in sys.argv:
        save(OUT, [r for h in (0.001, 0.0005) for r in inspect(h)])
    audit()
