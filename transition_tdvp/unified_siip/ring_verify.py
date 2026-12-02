"""Recheck stored final roots and select matched-accuracy ring trajectories."""

import csv
import gzip
import json
from pathlib import Path
import numpy as np
from ..root_only_certified.ring_native import fetch
from ..root_only_certified.ring_observer import vector
from ..spcg_galerkin_scaling.ring_reference import references
from .ring import Adapter
from .ring_study import OUT, aggregate


def journals():
    for path in sorted(OUT.glob("ring_*.json.gz")):
        try:
            with gzip.open(path, "rt") as stream:
                data = json.load(stream)
        except (ValueError, EOFError):
            continue
        yield path, data


def verify():
    checked = []
    for path, data in journals():
        summary = data["summary"]
        n = summary["n"]
        records, scores = data["records"], data["scores"]
        if "continuation" in data:
            link = data["continuation"]
            with gzip.open(OUT / f"ring_{link['source']}.json.gz", "rt") as stream:
                original = json.load(stream)
            assert records[: len(original["records"])] == original["records"]
            assert scores[: len(original["scores"])] == original["scores"]
            assert link["from_time"] == original["summary"]["reached"]
            assert summary["seconds"] >= original["summary"]["seconds"]
        accepted = [r for r in records if r["accepted"]]
        assert len(accepted) == len(scores)
        assert np.all(np.diff([q["t"] for q in scores]) > 0)
        assert scores[-1]["t"] == summary["reached"]
        assert summary["complete"] == (summary["reached"] == summary["T"])
        raw = np.load(path.with_name(path.name.removesuffix(".json.gz") + ".npz"))
        root = fetch(raw, "", n)
        assert abs(Adapter.norm(root) - 1) < 1e-9
        if n <= 16:
            target = np.sqrt(
                np.maximum(
                    next(
                        references(n, summary["alpha"], "uniform", [summary["reached"]])
                    ),
                    0,
                )
            )
            error = float(np.linalg.norm(vector(root) - target))
            assert abs(error - summary["terminal"]) < 3e-8, (
                path,
                error,
                summary["terminal"],
            )
            assert abs(max(q["signed"] for q in scores) - summary["peak"]) < 1e-14
        else:
            error = None
        stages = [z for row in records for z in row.get("stages", [])]
        final = scores[-1]
        checked.append(
            dict(
                case=summary["case"],
                n=n,
                alpha=summary["alpha"],
                reached=summary["reached"],
                final_error_rechecked=error,
                matvecs=sum(s["matvecs"] for s in stages),
                stages=len(stages),
                force_calls=sum(not s.get("reused", False) for s in stages),
                unconverged=sum(not s.get("converged", True) for s in stages),
                reused=sum(s.get("reused", False) for s in stages),
                max_relative=max(
                    (s.get("relative_residual", 0) for s in stages), default=0
                ),
                final_rank_floor=final.get("rank_floor"),
                final_achievable=final.get("achievable"),
            )
        )
    write("ring_audit.csv", checked)
    return checked


def write(name, rows):
    if not rows:
        return
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def matched():
    current = [d["summary"] for _, d in journals()]
    baseline = Path(__file__).parents[1] / "offcritical_siip/results/ring_summary.csv"
    previous = list(csv.DictReader(baseline.open())) if baseline.exists() else []
    rows = []
    for n in (6, 10, 14, 16, 32):
        for a in (0.15, 0.3, 0.44, 0.8):
            for target in (0.001, 0.01):
                new = [
                    d
                    for d in current
                    if d["n"] == n
                    and d["alpha"] == a
                    and d["complete"]
                    and d["T"] == 8
                    and d["peak"] is not None
                    and d["peak"] <= target
                ]
                old = [
                    d
                    for d in previous
                    if int(d["n"]) == n
                    and float(d["alpha"]) == a
                    and d["completed"] == "True"
                    and float(d["T"]) == 8
                    and d["peak"]
                    and float(d["peak"]) <= target
                ]
                q = min(new, key=lambda d: d["seconds"]) if new else None
                p = min(old, key=lambda d: float(d["seconds"])) if old else None
                rows.append(
                    dict(
                        n=n,
                        alpha=a,
                        target=target,
                        case=q["case"] if q else None,
                        peak=q["peak"] if q else None,
                        bond=q["largest_bond"] if q else None,
                        seconds=q["seconds"] if q else None,
                        previous=p["case"] if p else None,
                        previous_seconds=float(p["seconds"]) if p else None,
                        previous_peak=float(p["peak"]) if p else None,
                        speedup=float(p["seconds"]) / q["seconds"] if p and q else None,
                    )
                )
    write("ring_matched.csv", rows)
    ablations = []
    for target in (0.001, 0.01):
        for label, prefix in [
            ("default", ("base_", "tol")),
            ("identity", ("identity_",)),
            ("cold", ("cold_",)),
            ("no_sign", ("no_sign_",)),
            ("fixed_bond", ("fixed_bond_",)),
            ("short_solve", ("short_solve_",)),
            ("tight_solve", ("tight_solve_",)),
            ("thin_work", ("thin_work_",)),
            ("heun", ("heun_",)),
            ("fixed_time", ("fixed_time_",)),
        ]:
            options = [
                d
                for d in current
                if d["n"] == 10
                and d["alpha"] == 0.44
                and d["complete"]
                and d["case"].startswith(prefix)
                and d["peak"] <= target
            ]
            q = min(options, key=lambda d: d["seconds"]) if options else None
            ablations.append(
                dict(
                    target=target,
                    variant=label,
                    case=q["case"] if q else None,
                    peak=q["peak"] if q else None,
                    seconds=q["seconds"] if q else None,
                    bond=q["largest_bond"] if q else None,
                )
            )
    write("ring_ablations.csv", ablations)


if __name__ == "__main__":
    aggregate()
    checked = verify()
    matched()
    print(
        "Verified", len(checked), "stored final roots and all accepted score records."
    )
