"""Regenerate bulk information and independent rank estimates without evolving a numerical state."""

from pathlib import Path
import csv
from . import bulk, spatial_rank

OUT = Path(__file__).parent / "results"


def save(name, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("empty output")
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    print(
        save("bulk_cmi.csv", bulk.rows()), "bulk CMI and slope comparisons", flush=True
    )
    print(
        save("spatial_ranks.csv", spatial_rank.rows()),
        "exact-root rank comparisons",
        flush=True,
    )
