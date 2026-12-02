"""Common-state native force comparisons against independently resolved odd-sector forces."""

import csv
from pathlib import Path
import numpy as np
from ..root_only_certified.ring_native import OUT as OLD, load, fetch
from ..root_only_certified.ring_observer import vector
from ..spcg_galerkin_scaling.ring_force import forces
from ..swssb import swssb_generator
from ..root_only_certified import ring_tt as tt
from .ring_force import force


def main():
    rows = []
    tt.FAST_REDUCE.set(True)
    for n, cap, t in ((6, 4, 2.0), (6, 8, 2.0), (8, 4, 2.0), (8, 8, 2.0), (10, 4, 1.0)):
        path = next(
            d
            for d in sorted(OLD.glob(f"N{n}_a0.44_D{cap}_G_product_T*_h0.*"))
            if any("checkpoint" in r and abs(r["t"] - t) < 1e-10 for r in load(d))
        )
        rec = next(
            r for r in load(path) if "checkpoint" in r and abs(r["t"] - t) < 1e-10
        )
        with np.load(path / "path.npz") as f:
            x = fetch(f, rec["checkpoint"], n)
        z = vector(x)
        b = swssb_generator(n, 0.44) @ (z * z)
        fa, details = forces(z, x.a, b, "E-A", diagnostics=True)
        fg, _ = forces(z, x.a, b, "E-G")
        for arm, ref in (("A", fa), ("G", fg)):
            for metric in ("identity", "product", "pair", "chain1", "chain2") + (
                ("jacobi",) if arm == "G" else ()
            ):
                for budget in (2, 8, 60):
                    vel, _warm, s = force(x, 0.44, arm, 32, metric, 1e-9, budget)
                    rows.append(
                        dict(
                            n=n,
                            cap=cap,
                            t=t,
                            archive=path.name,
                            arm=arm,
                            metric=metric,
                            iteration_budget=budget,
                            error_vs_own=float(np.linalg.norm(vector(vel) - ref)),
                            exact_difference=float(np.linalg.norm(fa - fg)),
                            exact_relative_gap=details["proj_relative"],
                            condition_projected=details["max_K"] / details["min_K"],
                            **s,
                        )
                    )
    with (Path(__file__).parent / "results/ring_frozen.csv").open(
        "w", newline=""
    ) as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
