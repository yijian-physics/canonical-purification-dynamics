"""Independent every-step root scores for the trusted/unprotected four-site stress."""

import csv
import json
from .pump_spatial import run
from .pump_runs import OUT
from .observers import score


def audit():
    rows = []
    for suffix in ("", "_trust0.25"):
        key = "n4_chi16_k8_ds0.09_open0.001_t64_exact" + suffix
        original = json.loads((OUT / (key + ".json")).read_text())
        times = [v["t"] for v in original["events"]]
        stored = []
        points = list(
            run(
                4,
                16,
                times,
                ds=0.09,
                corrections=8,
                exact=True,
                trust=0.25 if suffix else None,
                step_observer=lambda t, x: stored.append((t, x)),
            )
        )
        for t, x in [(t, x) for t, x, r in points[:2]] + stored:
            scored = score("pump", t, x)
            rows.append(dict(run=key, t=t, signed_actual=scored["signed_actual"]))
        original_error = original["events"][-1]["signed_actual"]
        if abs(rows[-1]["signed_actual"] - original_error) > 1e-8:
            raise ValueError("stress endpoint replay changed")
    with (OUT / "every_step.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    rows = audit()
    for name in sorted(set(v["run"] for v in rows)):
        records = [v for v in rows if v["run"] == name]
        print(name, len(records), max(v["signed_actual"] for v in records))
