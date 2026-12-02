"""Replay physical historical meshes and check published errors against the archive."""

import csv
import numpy as np
from ..spcg_galerkin_scaling.ring_runs import Case, integrate
from ..spcg_galerkin_scaling.ring_reference import references
from ..root_only_certified.ring_native import OUT as OLD, fetch, load
from ..root_only_certified.ring_observer import vector
from .ring_runs import OUT


def main():
    rows = []
    for n, cap in ((6, 4), (6, 8), (8, 4), (8, 8)):
        for arm, name in (("A", "A-PCG"), ("G", "G-P")):
            c = Case(n, 0.44, cap, name, fixed=0.2)
            states = [s[0] for r, s in integrate(c) if s is not None]
            p = next(references(n, 0.44, "uniform", [8.0]))
            folder = next(
                OLD.glob(f"N{n}_a0.44_D{cap}_{arm}_product_T8_h0.2_w16*legacy")
            )
            last = [r for r in load(folder) if "checkpoint" in r][-1]
            with np.load(folder / "path.npz") as data:
                old = vector(fetch(data, last["checkpoint"], n))
            e = np.linalg.norm(states[-1] - np.sqrt(p))
            prior = np.linalg.norm(old - np.sqrt(p))
            if abs(prior - e) > 2e-5:
                raise AssertionError((n, cap, arm, prior, e))
            rows.append(
                dict(
                    n=n,
                    cap=cap,
                    alpha=0.44,
                    arm=arm,
                    T=8.0,
                    archived=prior,
                    reproduced=e,
                    signed_distance_between_runs=np.linalg.norm(old - states[-1]),
                    source=folder.name,
                )
            )
    with (OUT.parent / "ring_baseline.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
