"""Offline force/refinement diagnostics on archived numerical pump roots.

The exact-time derivative is a reference observer only. The incoming numerical
root differs from that reference, so this is not a residual-correctness test at
an identical state. It diagnoses whether refining that incoming error toward a
smaller projected residual improves the physical trajectory velocity.
"""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import matrix, tn
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from transition_tdvp.offcritical_siip import pump as physical
from transition_tdvp.offcritical_siip.pump_study import dense_root
from transition_tdvp.projected import _COORDS, _LEFT
from transition_tdvp.pump_scaling.numerics import Correction, refine
from transition_tdvp.spcg_galerkin_scaling.charge_frame import make_space
from transition_tdvp.unified_siip.solver import SolverConfig, solve
from transition_tdvp.vacuum_spatial_tdvp.pump_spatial import pair_ops


def main():
    records = []
    for n, gamma in [(8, 0), (8, 1), (12, 0), (12, 1)]:
        path = (
            Path("transition_tdvp/unified_siip/results")
            / f"pump_lean_a0.001_n{n}_g{gamma}.npz"
        )
        packed = np.load(path)
        index = np.where(packed["times"] == 0.125)[0]
        if not len(index):
            index = [len(packed["times"]) - 1]
        idx = int(index[0])
        t = float(packed["times"][idx])
        x = tn.MPS(n, max_bond=16)
        x.tensors = [packed[f"x{idx}_{j}"] for j in range(n)]
        x.center = n - 1
        tick = perf_counter()
        space = make_space(x)
        frame = space.frame
        left = [np.einsum("asb,ist->aitb", a, _LEFT) for a in x.tensors]

        def action(v, frame=frame, left=left):
            return 2 * encode_action(frame, left, frame.decode(v)).real

        b = physical.projected_rhs(x, space, gamma)
        k = physical.current_coefficient(x, gamma)
        rails = [
            np.einsum("ps,lsir->lpir", _COORDS.conj(), o, optimize=True)
            for o in pair_ops(n, k)
        ]
        seed = encode_action(frame, rails, x).real
        radial = space.encode(x)
        reference = None
        if n <= 8:
            eps = 1e-5
            reference = (
                dense_root(n, t + eps, gamma) - dense_root(n, t - eps, gamma)
            ) / (2 * eps)
        setup = perf_counter() - tick
        for name, cfg in [
            ("gmres1", SolverConfig(iterations=1, rtol=1e-3)),
            ("gmres8", SolverConfig(iterations=8, rtol=1e-5)),
            ("predictor", Correction(iterations=0)),
            ("range1", Correction(iterations=1)),
            ("range3", Correction()),
            ("range8", Correction(iterations=8)),
            ("unbounded_range3", Correction(trust=None)),
            ("bounded_residual3", Correction(range_start=False)),
        ]:
            tick = perf_counter()
            if isinstance(cfg, SolverConfig):
                v, info = solve(action, b, initial=seed, config=cfg)
            else:
                v, info = refine(action, b, seed, cfg)
            elapsed = perf_counter() - tick
            v = v - (v @ radial) * radial
            item = dict(
                n=n,
                gamma=gamma,
                t=t,
                variant=name,
                bond=x.bond_dimension(),
                dimension=space.dimension,
                setup_seconds=setup,
                solve_seconds=elapsed,
                **info,
            )
            item["correction_ratio"] = float(
                np.linalg.norm(v - seed) / np.linalg.norm(seed)
            )
            if reference is not None:
                item["force_error"] = float(
                    np.linalg.norm(matrix(space.decode(v)) - reference)
                )
            records.append(item)
            print(
                n,
                gamma,
                name,
                item["relative_residual"],
                item["correction_ratio"],
                item.get("force_error"),
                elapsed,
                flush=True,
            )
    Path("transition_tdvp/pump_scaling/results/numerics_forces.json").write_text(
        json.dumps(records, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
