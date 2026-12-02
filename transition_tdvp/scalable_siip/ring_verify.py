"""Reopen numerical terminal roots, replay signed scores and reconcile accepted ledgers."""

from collections import Counter
from dataclasses import asdict
from fractions import Fraction
import csv
import gzip
import json

import numpy as np

from .ring_study import OUT, cases, collect
from ..root_only_certified.ring_native import fetch
from ..root_only_certified.rational_ring import sqrt_bounds, up_decimal
from ..root_only_certified.ring_observer import vector
from ..root_only_certified.ring_tt import stable_norm
from ..spcg_galerkin_scaling.ring_reference import references
from ..optimized_comparison.ring_large import translation_lower


def main():
    collect()
    designs = dict(cases())
    count = Counter()
    covered = set()
    worst = 0.0
    segment_rows = []
    for path in sorted(OUT.glob("ring_*.json.gz")):
        with gzip.open(path, "rt") as f:
            q = json.load(f)
        s = q["summary"]
        name = s["case"]
        covered.add(name)
        expected = asdict(designs[name])
        actual = {
            "continuous": False,
            "fused": False,
            "direct": False,
            "arithmetic": "float",
            "max_proposals": 100000,
            **q["config"],
        }
        if expected != actual:
            raise ValueError(("parameter mismatch", name, expected, actual))
        pts = q["scores"]
        accepted = [r for r in q["records"] if r["accepted"]]
        if (
            len(pts) != len(accepted)
            or pts[0]["t"] != 0.0
            or len(accepted) != s["steps"] + 1
        ):
            raise ValueError(name)
        for p, r in zip(pts, accepted):
            if r.get("signed_upper") is not None and "error" in p:
                if p["error"] > r["signed_upper"] + 3e-11:
                    raise ValueError(("endpoint exceeds certificate", name, p["t"]))
            if "outward_decimal" in r:
                if "error" in p and float(r["outward_decimal"]) + 3e-11 < p["error"]:
                    raise ValueError(("outward enclosure", name))
                if q["config"]["target"] and p["t"] > 0:
                    ceiling = (
                        Fraction(str(q["config"]["target"]))
                        * Fraction(p["t"])
                        / Fraction(s["T"])
                    )
                    if Fraction(r["outward_decimal"]) > ceiling + Fraction(1, 10**12):
                        raise ValueError(("gate", name))
                count["outward_endpoints"] += 1
        if s["peak_upper"] is not None:
            exact = actual["arithmetic"] == "outward"
            estimates = []
            for j in range(1, len(pts)):
                left, right = accepted[j - 1], accepted[j]
                if exact:
                    dt = Fraction(pts[j]["t"]) - Fraction(pts[j - 1]["t"])
                    hi = max(
                        Fraction(left["outward_decimal"]),
                        Fraction(right["outward_decimal"]),
                    )
                    span = hi + sqrt_bounds(dt * s["n"] / 2)[1]
                else:
                    dt = pts[j]["t"] - pts[j - 1]["t"]
                    span = max(left["signed_upper"], right["signed_upper"]) + np.sqrt(
                        dt * s["n"] / 2
                    )
                estimates.append(span)
            segment_rows.append(
                dict(
                    case=name,
                    arithmetic=actual["arithmetic"],
                    endpoint_peak=s["peak_upper"],
                    linear_segment_upper=up_decimal(max(estimates))
                    if exact
                    else float(max(estimates)),
                )
            )
        stages = sum(len(r.get("stages", ())) for r in q["records"])
        if (
            sum(z["matvecs"] for r in q["records"] for z in r.get("stages", ()))
            != s["matvecs"]
        ):
            raise ValueError(("matvec count", name))
        with np.load(path.with_name("ring_" + name + ".npz")) as z:
            x = fetch(z, "", s["n"])
            t = float(z["t"])
        if t != pts[-1]["t"] or t != s["reached"] or abs(stable_norm(x) - 1) > 2e-10:
            raise ValueError(("terminal root", name))
        if abs(translation_lower(x) - s["translation_lower"]) > 2e-10:
            raise ValueError(("symmetry", name))
        if s["n"] <= 16:
            ref = next(references(s["n"], s["alpha"], "uniform", [t]))
            replay = np.linalg.norm(vector(x) - np.sqrt(np.maximum(ref, 0.0)))
            delta = abs(replay - s["endpoint"])
            worst = max(worst, float(delta))
            if delta > 2e-9:
                raise ValueError(("terminal signed replay", name))
            count["independent_full_endpoints"] += 1
        count["cases"] += 1
        count["completed"] += int(s["completed"])
        count["accepted_steps"] += s["steps"]
        count["force_stages"] += stages
    with (OUT / "ring_segments.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(segment_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(segment_rows)
    if covered != set(designs):
        raise ValueError(
            ("Missing or unmatched ring prescriptions", set(designs) ^ covered)
        )
    result = dict(**count, worst_full_replay_difference=worst)
    (OUT / "ring_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
