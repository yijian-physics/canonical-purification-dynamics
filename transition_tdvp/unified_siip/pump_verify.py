"""Audit pump journals, match global accuracy, and optionally rescore saved roots."""

import argparse
import csv
import gzip
import json

import numpy as np

from factor_tdvp.tangent_solver import tn
from .pump_study import OUT, observe


def verify(snapshot_cases=()):
    records = []
    matched = []
    stored = 0
    for path in sorted(OUT.glob("pump_*.json.gz")):
        if path.name.startswith("pump_loose"):
            continue  # Pre-fix clock experiments are outside this archive.
        with gzip.open(path, "rt") as stream:
            data = json.load(stream)
        summary = dict(data["summary"])
        rows = data["rows"]
        accepted = [row for row in rows if row["accepted"]]
        times = [row["t"] for row in accepted]
        assert times[0] == 0 and np.all(np.diff(times) > 0), path
        assert summary["complete"] == (times[-1] == summary["T"]), path
        assert summary["steps"] == len(accepted) - 1, path
        assert summary["rejected"] == len(rows) - len(accepted), path
        for row in accepted:
            assert 0 <= row["score"]["lower"] <= row["score"]["upper"], path
        maximum = max(row["score"]["upper"] for row in accepted)
        assert maximum == summary["peak_upper"], path
        current = 0.0
        for row in rows:
            if row["accepted"]:
                current = row["t"]
            else:
                assert row["t"] == current, path
        if rows[-1].get("stopped"):
            summary["status"] = rows[-1].get("reason", rows[-1]["kind"])
        cfg = data["config"]
        stages = [stage for row in rows for stage in row["stages"]]
        summary.update(
            matvecs=sum(stage["matvecs"] for stage in stages),
            force_stages=len(stages),
            force_evaluations=sum(not stage.get("reused", False) for stage in stages),
            peak_dimension=max(
                (stage.get("dimension", 0) for stage in stages), default=0
            ),
            solver_iterations=cfg["solver"]["iterations"],
            time_first=cfg.get("time_first", False),
            reuse_endpoint_force=cfg.get("reuse_endpoint_force", False),
            positivity_tol=cfg.get("positivity_tol", cfg["atol"]),
        )
        tag = summary["case"]
        summary["variant"] = (
            tag[3:].split("_a")[0]
            if tag.startswith("ab_")
            else "lean"
            if "lean_" in tag
            else "reuse"
            if tag.startswith("reuse_")
            else "baseline"
        )
        records.append(summary)
        if tag in snapshot_cases:
            packed = np.load(path.with_suffix("").with_suffix(".npz"))
            n = int(packed["n"])
            for k, t in enumerate(packed["times"]):
                x = tn.MPS(n, max_bond=summary["max_cap"])
                x.tensors = [packed[f"x{k}_{j}"] for j in range(n)]
                x.center = n - 1
                actual = observe(x, float(t), summary["gamma"])
                old = next(row["score"] for row in accepted if row["t"] == t)
                assert abs(actual["upper"] - old["upper"]) < 1e-9, (tag, t)
                assert abs(actual["lower"] - old["lower"]) < 1e-9, (tag, t)
                stored += 1
    assert records
    groups = sorted({(r["n"], r["gamma"], r["T"], r["variant"]) for r in records})
    for n, gamma, horizon, variant in groups:
        for target in (1e-3, 1e-2):
            candidates = [
                r
                for r in records
                if (r["n"], r["gamma"], r["T"], r["variant"])
                == (n, gamma, horizon, variant)
                and r["complete"]
                and r["peak_upper"] <= target
            ]
            winner = (
                min(candidates, key=lambda r: r["evolution_seconds"])
                if candidates
                else {}
            )
            matched.append(
                dict(
                    n=n,
                    gamma=gamma,
                    T=horizon,
                    variant=variant,
                    target=target,
                    matched=bool(candidates),
                    case=winner.get("case", ""),
                    peak_upper=winner.get("peak_upper", ""),
                    evolution_seconds=winner.get("evolution_seconds", ""),
                    peak_bond=winner.get("peak_bond", ""),
                )
            )
    for name, items in (("summary", records), ("matched", matched)):
        with (OUT / f"pump_{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(items[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(items)
    result = dict(
        cases=len(records),
        completed=sum(r["complete"] for r in records),
        accepted=sum(r["steps"] + 1 for r in records),
        force_stages=sum(r["force_stages"] for r in records),
        rescored_roots=stored,
        matched_groups=sum(row["matched"] for row in matched),
    )
    (OUT / "pump_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="*")
    verify(parser.parse_args().snapshots)
