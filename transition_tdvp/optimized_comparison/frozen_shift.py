"""Replay shifted-range assumptions on fixed published-trajectory checkpoints."""

import csv
import gzip
import json
from pathlib import Path
import numpy as np
from factor_tdvp.tangent_solver import tn, matrix, matrix_to_mpo
from ..spcg_galerkin_scaling.projected_solver import Problem
from ..coherent_long_time import tdvp
from ..coherent import make_fermion
from .force_range import audit

BASE = Path(__file__).parent / "results"


def write(file, rows):
    with (BASE / file).open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    summaries = []
    points = []
    for model, patterns in (
        ("pump", ("matched_?_n4_c16_w16_*_r0.json.gz",)),
        (
            "spin",
            (
                "S-*_matched_n4_c16_m1_t32_r0_*.json.gz",
                "S-*_matched_n6_c8_m1_t32_r0_*.json.gz",
            ),
        ),
    ):
        for pattern in patterns:
            for path in sorted((BASE / model).glob(pattern)):
                with gzip.open(path, "rt") as f:
                    raw = json.load(f)
                cfg = raw.get("config", raw.get("settings"))
                stages = [
                    s.get("force", s)
                    for row in raw.get("journal", raw.get("rows"))
                    for s in row.get("stages", [])
                ]
                if not stages:
                    continue
                unverified = [
                    s
                    for s in stages
                    if s["shift"] > 0
                    and not s["positive_range"]
                    and s.get("minimum_pair_sum") is None
                    and s["method"] not in ("projected_lsmr", "ambient_cgls")
                ]
                arm, n = cfg["arm"], cfg["n"]
                shift = stages[0]["shift"]
                prefix = "x" if model == "pump" else "r"
                case_rows = []
                with np.load(
                    str(path).replace(".json.gz", ".npz"), allow_pickle=False
                ) as saved:
                    for j, t in enumerate(saved["times"]):
                        if t == 0:
                            continue
                        if n > 4 and not any(
                            abs(t - v) < 1e-10
                            for v in (cfg["opening"], 0.125, 1, 8, 32)
                        ):
                            continue
                        a = tn.MPS(n)
                        a.tensors = [saved[f"{prefix}{j}_{i}"] for i in range(n)]
                        a.max_bond = a.bond_dimension()
                        a.center = n - 1
                        if model == "spin":
                            source = tdvp.generator(tdvp.multiply(a, a))
                        else:
                            x = matrix(a)
                            source = matrix_to_mpo(make_fermion(n).rhs(x @ x), n)
                        p = Problem(a, a, "none", 1e-12)
                        out = audit(a, source, arm, p, p.space.dimension, shift)
                        case_rows.append(
                            dict(
                                model=model,
                                arm=arm,
                                file=path.name,
                                n=n,
                                t=t,
                                shift=shift,
                                dimension=p.space.dimension,
                                minimum=out["minimum"],
                                minimum_absolute=out["smallest"],
                                nullity=out["nullity"],
                                cutoff=out["threshold"],
                                removed=out["removed"],
                                geometry=out["geometry"],
                            )
                        )
                gaps = [
                    r["minimum_absolute"]
                    for r in case_rows
                    if r["minimum_absolute"] is not None
                ]
                points += case_rows
                summaries.append(
                    dict(
                        model=model,
                        arm=arm,
                        file=path.name,
                        n=n,
                        actual_stages=len(stages),
                        shift_without_range_evidence=len(unverified),
                        warm_at_such_stage=sum(
                            s.get("warm_used", False) for s in unverified
                        ),
                        saved_positive_time_points=len(case_rows),
                        resolved_absolute_gap_points=len(gaps),
                        minimum_absolute_gap=min(gaps, default=None),
                        found_nullity_points=sum(
                            (r["nullity"] or 0) > 0 for r in case_rows
                        ),
                        positive_lower_bound_points=sum(
                            r["minimum"] > 1e-14 for r in case_rows
                        ),
                    )
                )
    write("frozen_shifted_archives.csv", summaries)
    write("frozen_shifted_points.csv", points)
    print(len(summaries), "archived settings,", len(points), "stored roots")


if __name__ == "__main__":
    main()
