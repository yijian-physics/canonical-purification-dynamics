"""Audit complete/prefix journals and independently rescore saved S120 roots."""

import gzip
import json

import numpy as np

from factor_tdvp.tangent_solver import tn

from ..offcritical_siip.spin_score import score
from .spin_study import OUT, aggregate, matched_ablations


def verify():
    reports = []
    snapshots = 0
    for path in sorted(OUT.glob("*.json.gz")):
        data = json.load(gzip.open(path, "rt"))
        rows, summary = data["rows"], data["summary"]
        accepted = [r for r in rows if r.get("accepted", True)]
        times = [r["t"] for r in accepted]
        assert times[0] == 0 and all(b > a for a, b in zip(times, times[1:]))
        assert summary["reached"] == times[-1]
        assert summary["complete"] == (times[-1] == summary["T"])
        assert summary["accepted"] == len(accepted) - 1
        scores = [r["score"]["upper"] for r in accepted if "score" in r]
        assert np.isclose(max(scores), summary["peak_upper"], rtol=1e-12, atol=1e-15)
        for label in ("worst", "terminal"):
            file = path.with_name(summary["case"] + "_" + label + ".npz")
            if not file.exists():
                continue
            saved = np.load(file)
            n = summary["n"]
            x = tn.MPS(n, max_bond=summary["peak_bond"])
            x.tensors = [saved[f"core{j}"] for j in range(n)]
            result = score(x, float(saved["t"]), float(saved["gamma"]), dense_limit=8)
            expected = (
                summary["peak_upper"] if label == "worst" else summary["terminal_upper"]
            )
            assert np.isclose(result["upper"], expected, atol=2e-10, rtol=2e-9)
            snapshots += 1
        reports.append(summary["case"])
    aggregate()
    matched_ablations()
    result = dict(journals=len(reports), snapshots=snapshots, verified=reports)
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    verify()
