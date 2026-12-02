"""Reconcile off-critical trajectories, replay saved tensors, and table accuracy frontiers."""

import argparse
import csv
import gzip
import json
from collections import Counter
from dataclasses import asdict
from fractions import Fraction

import numpy as np

from ..optimized_comparison.ring_large import translation_lower
from ..root_only_certified.ring_native import fetch
from ..root_only_certified.ring_observer import vector
from ..scalable_siip.ring_representation import bounds
from ..spcg_galerkin_scaling.ring_reference import references
from .ring_counts import tensor_counts, witnessed
from .ring_study import OUT, design, locate


def save(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partial", action="store_true", help="summarize only completed study jobs"
    )
    args = parser.parse_args()
    summary = []
    checkpoints = []
    startup_rank = []
    force_ranges = []
    missing = []
    counts = Counter()
    largest_delta = 0.0
    for item in design():
        group, name, cfg, old = item
        path = locate(item)
        if not path.exists():
            missing.append(name)
            continue
        with gzip.open(path, "rt") as f:
            journal = json.load(f)
        s = journal["summary"]
        if s["case"] != (old or name):
            raise ValueError(("wrong trajectory", name))
        # Old archived configs predate optional continuous guarding and fused controls.
        defaults = {
            "continuous": False,
            "arithmetic": "float",
            "max_proposals": 100000,
            "direct": False,
            "fused": False,
        }
        if dict(defaults, **journal["config"]) != asdict(cfg):
            raise ValueError(("config", name))
        rows = journal["scores"]
        ok = [r for r in journal["records"] if r["accepted"]]
        ts = [z["t"] for z in rows]
        if (
            len(rows) != len(ok)
            or ts[0] != 0.0
            or ts[-1] != s["reached"]
            or any(b <= a for a, b in zip(ts, ts[1:]))
        ):
            raise ValueError(("nonchronological grid", name))
        for z, r in zip(rows, ok):
            hi = r.get("signed_upper")
            if (
                z.get("error") is not None
                and hi is not None
                and z["error"] > hi + 3e-10
            ):
                raise ValueError(("gate contradicted", name, z["t"], hi, z["error"]))
            # The printed upper bound has been rounded upward to 12 decimals.
            if (
                r.get("outward_decimal")
                and z["t"] > 0
                and Fraction(r["outward_decimal"])
                > Fraction(str(cfg.target)) * Fraction(z["t"]) / Fraction(cfg.T)
                + Fraction(1, 10**12)
            ):
                raise ValueError(("unchecked endpoint", name, z["t"]))
            if (
                z["t"]
                not in (0.0, 0.001, 0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
                and z["t"] != ts[-1]
            ):
                continue
            point = {
                "group": group,
                "case": name,
                "n": cfg.n,
                "alpha": cfg.alpha,
                "cap": cfg.cap,
                "t": z["t"],
                "realized_bond": z["bond"],
                "signed": z.get("error"),
                "certified_upper": hi,
                "translation_lower": z.get("translation_lower"),
                "schmidt_floor": z.get("schmidt_floor"),
                "achievable": z.get("ttsvd"),
            }
            if z.get("ttsvd") is not None:
                if z["schmidt_floor"] > min(z["ttsvd"], z["error"]) + 3e-9:
                    raise ValueError(("inconsistent rank floor", name, z["t"]))
                point.update(
                    excess_lower=max(0.0, z["error"] - z["ttsvd"]),
                    excess_upper=max(0.0, z["error"] - z["schmidt_floor"]),
                )
            checkpoints.append(point)
        with np.load(path.with_suffix("").with_suffix(".npz")) as z:
            x = fetch(z, "", cfg.n)
            if float(z["t"]) != ts[-1]:
                raise ValueError(("terminal tensor time", name))
        if abs(translation_lower(x) - s["translation_lower"]) > 2e-10:
            raise ValueError(("terminal translation defect", name))
        if s["endpoint"] is not None:
            p = next(references(cfg.n, cfg.alpha, "uniform", [ts[-1]]))
            err = np.linalg.norm(vector(x) - np.sqrt(np.maximum(p, 0)))
            delta = abs(err - s["endpoint"])
            if delta > 5e-9:
                raise ValueError(("signed replay mismatch", name, delta))
            largest_delta = max(largest_delta, delta)
            counts["exact_terminal_replays"] += 1
            if abs(max(z["error"] for z in rows) - s["peak"]) > 1e-14:
                raise ValueError(("peak mismatch", name))
        if group == "startup" and cfg.n == 64:
            for cap in (1, 2, 4):
                startup_rank.append(
                    dict(
                        case=name,
                        n=cfg.n,
                        alpha=cfg.alpha,
                        t=ts[-1],
                        candidate_cap=cap,
                        endpoint_bound=ok[-1]["outward_decimal"],
                        **bounds(x, cap, Fraction(ok[-1]["outward_decimal"])),
                    )
                )
        target = 1e-3
        if cfg.target and s["completed"] and s["peak_upper"] <= target:
            decision = "outward pass"
        elif s["peak"] is not None and s["peak"] > target:
            decision = "observed failure"
        elif max((q.get("translation_lower", 0.0) for q in rows), default=0.0) > target:
            decision = "symmetry lower proves failure"
        elif s["peak"] is not None and s["completed"]:
            decision = "observed pass"
        else:
            decision = "unresolved"
        stages = [v for r in journal["records"] for v in r.get("stages", ())]
        if (
            sum(v["matvecs"] for v in stages) != s["matvecs"]
            or s["steps"] != len(ok) - 1
        ):
            raise ValueError(("work mismatch", name))
        summary.append(
            dict(
                group=group,
                source="scalable_siip archive" if old else "new trajectory",
                case=name,
                journal=path.relative_to(OUT.parent.parent).as_posix(),
                **{k: v for k, v in s.items() if k != "case"},
                order=cfg.order,
                iterations=cfg.iterations,
                metric=cfg.metric,
                fused=cfg.fused,
                arithmetic=cfg.arithmetic if cfg.certificate_order else "",
                proof_block=(
                    int(name.rsplit("_", 1)[-1]) if group == "signwindow" else 3
                )
                if cfg.arithmetic == "outward"
                else "",
                budget=cfg.target,
                gate_seconds=sum(
                    r.get("seconds", 0.0) - r.get("force_seconds", 0.0)
                    for r in journal["records"]
                ),
                observed_peak_time=max(rows, key=lambda z: z["error"])["t"]
                if s["peak"] is not None
                else None,
                signed_1e3_endpoint_path=decision,
            )
        )
        if group == "resolved":
            by_solver = {}
            for state, rec in zip(rows, ok):
                for stage in rec.get("stages", []):
                    by_solver.setdefault(stage["solver"], []).append(
                        (state["t"], stage)
                    )
            for mode, samples in by_solver.items():
                residuals = [stage["projected_upper"] for _, stage in samples]
                force_ranges.append(
                    {
                        "case": name,
                        "n": cfg.n,
                        "alpha": cfg.alpha,
                        "h": cfg.h,
                        "solver": mode,
                        "stages": len(samples),
                        "first_step_end": samples[0][0],
                        "median_scaled_projected_upper": float(np.median(residuals)),
                        "max_scaled_projected_upper": max(residuals),
                        "peak_endpoint_negative_norm": max(
                            state["negative"] for state in rows
                        ),
                    }
                )
        counts["cases"] += 1
        counts["new" if not old else "archived"] += 1
        counts["accepted_steps"] += len(ok) - 1
        counts["stages"] += len(stages)
        counts["complete"] += int(s["completed"])
        counts["outward_endpoints"] += sum("outward_decimal" in z for z in ok)
    if missing and not args.partial:
        raise ValueError(("missing journals", missing))
    save("ring_summary.csv", summary)
    save("ring_path.csv", checkpoints)
    save("ring_force.csv", force_ranges)
    if startup_rank:
        save("ring_startup_ranks.csv", startup_rank)
    rankfile = OUT / "ring_rank.csv"
    if rankfile.exists():
        with rankfile.open() as f:
            ranks = list(csv.DictReader(f))
        rank_table = []
        for n in sorted({int(z["n"]) for z in ranks}):
            for a in (0.15, 0.3, 0.44, 0.8):
                for T in (8.0, 32.0, 128.0) if n <= 16 else (8.0,):
                    for eps in (1e-2, 1e-3, 1e-4):
                        data = [
                            z
                            for z in ranks
                            if int(z["n"]) == n
                            and float(z["alpha"]) == a
                            and float(z["t"]) <= T
                            and float(z["tolerance"]) == eps
                        ]
                        if not data or max(float(z["t"]) for z in data) != T:
                            raise ValueError(("absent rank path", n, a, T, eps))
                        rank_table.append(
                            {
                                "n": n,
                                "alpha": a,
                                "through": T,
                                "tolerance": eps,
                                "samples": len(data),
                                "necessary_rank": max(
                                    int(z["necessary_rank"]) for z in data
                                ),
                                "sufficient_rank": max(
                                    int(z["sufficient_rank"]) for z in data
                                ),
                            }
                        )
        save("ring_rank_path.csv", rank_table)
        counts["spatial_profiles"] = len(ranks)
    with (OUT / "ring_counts.csv").open() as f:
        sample_table = list(csv.DictReader(f))
    fixed = {item[1]: item for item in design() if item[0] == "fixed"}
    if set(fixed) != {row["case"] for row in sample_table} or len(fixed) != len(
        sample_table
    ):
        raise ValueError("count witness coverage")
    for row in sample_table:
        path = locate(fixed[row["case"]])
        n = int(row["n"])
        hist = np.array(json.loads(row["sampled_hist"]), dtype=int)
        with np.load(path.with_suffix("").with_suffix(".npz")) as z:
            num = tensor_counts(fetch(z, "", n))
        if hist.shape != (n + 1,) or hist.sum() != int(row["draws"]) or hist[::2].any():
            raise ValueError(("invalid sample histogram", row["case"]))
        np.testing.assert_allclose(
            num, json.loads(row["numerical_mass"]), atol=2e-12, rtol=2e-12
        )
        k, lo, rad = witnessed(
            hist, num, float(row["family_failure_probability"]) / len(sample_table)
        )
        if (
            k != int(row["threshold"])
            or abs(lo - float(row["signed_lower_99_99_family"])) > 2e-12
            or abs(rad - float(row["cdf_radius"])) > 2e-12
        ):
            raise ValueError(("statistical witness", row["case"]))
    counts["statistical_witnesses"] = len(sample_table)
    with (OUT / "ring_gaps.csv").open() as f:
        gaps = list(csv.DictReader(f))
    if len(gaps) != 40 or any(
        float(row["gap"]) <= 0 or float(row["residual"]) > 1e-8 for row in gaps
    ):
        raise ValueError("unresolved finite gap")
    counts["finite_gaps"] = len(gaps)
    evidence = dict(
        **counts, largest_replay_difference=float(largest_delta), missing=missing
    )
    (OUT / "ring_verification.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(evidence)


if __name__ == "__main__":
    main()
