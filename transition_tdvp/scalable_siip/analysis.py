"""Cross-model representation and evolution-error brackets, with matched physical time and rank."""

import csv
import gzip
import json
from pathlib import Path

OUT = Path(__file__).parent / "results"


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def write(name, rows):
    if not rows:
        raise ValueError("empty study table")
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(key for r in rows for key in r)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def compression_point(model, case, n, t, bond, lower, upper, floor, achievable):
    """Bracket excess above the *best spatial* approximation at the realized rank."""
    if floor > min(upper, achievable) + 1e-7 or lower > upper + 1e-10:
        raise ValueError((model, case, t, floor, lower, upper, achievable))
    return dict(
        model=model,
        case=case,
        n=n,
        t=t,
        bond=bond,
        signed_lower=lower,
        signed_upper=upper,
        rank_floor=floor,
        achievable=achievable,
        excess_lower=max(0.0, lower - achievable),
        excess_upper=max(0.0, upper - floor),
    )


def compression():
    rows = []
    for path in sorted(OUT.glob("ring_*.json.gz")):
        q = read(path)
        if "scores" not in q:
            continue
        for z in q["scores"]:
            if "schmidt_floor" in z:
                rows.append(
                    compression_point(
                        "ring",
                        q["summary"]["case"],
                        q["config"]["n"],
                        z["t"],
                        z["bond"],
                        z["error"],
                        z["error"],
                        z["schmidt_floor"],
                        z["ttsvd"],
                    )
                )
    for path in sorted(OUT.glob("pump_*.json.gz")):
        q = read(path)
        if (
            "path" not in q
            or "settings" not in q["summary"]
            or "requested" not in q["summary"]
        ):
            continue
        for z in q["path"]:
            if "cut_floor" in z:
                rows.append(
                    compression_point(
                        "pump",
                        q["summary"]["case"],
                        q["summary"]["settings"]["n"],
                        z["t"],
                        z["bond"],
                        z["signed_lower"],
                        z["signed_upper"],
                        z["cut_floor"],
                        z["achievable_upper"],
                    )
                )
    for path in sorted((OUT / "spin").glob("*.json.gz")):
        q = read(path)
        for z in q.get("rows", []):
            s = z.get("score", {})
            if "floor" in s:
                rows.append(
                    compression_point(
                        "spin",
                        q["summary"]["tag"],
                        q["config"]["n"],
                        z["t"],
                        z["bond"],
                        s["lower"],
                        s["upper"],
                        s["floor"],
                        s["ttsvd"],
                    )
                )
    return rows


def guard_rows():
    rows = []
    for f in sorted((OUT / "guard").glob("*.json.gz")):
        q = read(f)
        s = q["summary"]
        accepted = [r for r in q["steps"] if r["accepted"] and r["kind"] != "initial"]
        peak = max((r["peak"] for r in accepted), default=0.0)
        assert abs(peak - s["accepted_bound"]) < 1e-12 and peak <= s["target"]
        seen = [c for r in accepted for c in r.get("checks", [])]
        rows.append(
            dict(
                **s,
                largest_block=max((z["space"] for z in seen), default=0),
                largest_selected=max(
                    (z.get("selected_count", z["space"]) for z in seen), default=0
                ),
                ever_full_coverage=any(z.get("full_coverage", False) for z in seen),
                finite_global_arithmetic="binary64",
            )
        )
    return rows


if __name__ == "__main__":
    data = compression()
    write("representation_vs_evolution.csv", data)
    write("guard_summary.csv", guard_rows())
    print(len(data), "matched rank/time comparisons")
