"""Verify each spatial attempt against the stored signed endpoint history."""

import csv
from pathlib import Path

import numpy as np


def check():
    root = Path(__file__).parent / "spatial_data"
    files = sorted(root.glob("*_cost.csv"))
    assert len(files) == 19
    for path in files:
        with path.open() as f:
            (summary,) = csv.DictReader(f)
        with Path(str(path).replace("_cost", "_endpoints")).open() as f:
            rows = list(csv.DictReader(f))
        for row in rows + [summary]:
            assert all(np.isfinite(float(v)) for k, v in row.items() if v and k != "status")
        assert len(rows) == 1 + int(summary["steps"])
        assert rows[-1]["t"] == summary["reached"]
        assert int(rows[-1]["calls"]) <= int(summary["force_calls"])
        assert np.all(np.diff([float(r["t"]) for r in rows]) > 0.0)
        assert max(float(r["error"]) for r in rows) == float(summary["peak"])
        assert summary["first_fail"] == next(
            (r["t"] for r in rows if float(r["error"]) + 2.0e-6 >= 0.01), ""
        )
        if summary["status"] == "complete":
            assert float(summary["reached"]) == float(summary["target"])
        prefix = [r for r in rows if float(r["t"]) <= 0.01]
        peak = max(float(r["error"]) for r in prefix)
        print(path.stem, summary["status"], "through", prefix[-1]["t"], "peak", peak)


if __name__ == "__main__":
    check()
