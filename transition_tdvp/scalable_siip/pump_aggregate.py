"""Regenerate the pump's path, fixed-bond and acceptance-gate tables from receipts."""

import csv
import gzip
import json
from pathlib import Path

OUT = Path(__file__).parent / "results"


def save(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    cases = []
    clocks = []
    guards = []
    for path in sorted(OUT.glob("pump_*.json.gz")):
        with gzip.open(path, "rt") as stream:
            q = json.load(stream)
        s = q["summary"]
        cfg = s["settings"]
        p = q["path"]
        if "target" in s:
            allowed = [a for a in p if a["accepted"]]
            last = allowed[-1]
            assert len(allowed) == s["accepted"] + 1
            assert all(a["signed_upper"] <= s["target"] for a in allowed)
            t = 0.0
            accumulated = 0.0
            for a in p[1:]:
                assert a["before_ledger"] == accumulated
                assert a.get("independent_lower", 0) <= a["signed_upper"] + 3e-11
                if a["accepted"]:
                    assert a["t"] > t
                    t = a["t"]
                    accumulated = a["cumulative_increment"]
                else:
                    assert a["t"] == t
            guards.append(
                {
                    "case": s["case"],
                    "n": cfg["n"],
                    "T": s["stop"],
                    "reached": s["reached"],
                    "chi": cfg["cap"],
                    "work": cfg["work"],
                    "witness": s["witness_work"],
                    "witness_method": s.get("witness_method", "givens"),
                    "mesh": cfg["mesh"],
                    "threshold": s["target"],
                    "anchor_span": s.get("anchor_span", 0.0),
                    "accepted_fits": sum(
                        z.get("witness_refreshed", True) for z in allowed[1:]
                    ),
                    "complete": s["complete"],
                    "reference_scope": "every accepted endpoint"
                    if cfg["n"] <= 6
                    else "physical checkpoints and last accepted",
                    "accepted": s["accepted"],
                    "rejected": s["rejected"],
                    "peak_bound": s["max_bound"],
                    "reference_upper": s["independent_peak_upper"],
                    "final_witness_drift": last.get("cumulative_increment", 0),
                    "final_witness_distance": last.get("witness_distance", 0),
                    "final_witness_trunc_error": last.get("witness_discard", 0),
                    "seconds": s["elapsed"],
                    "certificate_seconds": s["certificate_seconds"],
                    "offline_seconds": s["offline_seconds"],
                    "issue": s["issue"],
                }
            )
            continue
        assert all(p[i]["t"] > p[i - 1]["t"] for i in range(1, len(p)))
        stages = [k for a in p for k in a.get("stages", [])]
        assert all(k["dimension"] <= 16 * cfg["n"] * cfg["cap"] ** 2 for k in stages)
        for a in p:
            if "cut_floor" in a:
                assert (
                    0
                    <= a["cut_floor"]
                    <= min(a["signed_upper"], a["achievable_upper"]) + 3e-9
                )
                clocks.append(
                    {
                        "case": s["case"],
                        "n": cfg["n"],
                        "t": a["t"],
                        "bond": a["bond"],
                        "signed_lower": a["signed_lower"],
                        "signed_upper": a["signed_upper"],
                        "rank_floor": a["cut_floor"],
                        "achievable_upper": a["achievable_upper"],
                        "dark_leakage": a["dark_leakage"],
                    }
                )
        cases.append(
            {
                "case": s["case"],
                "n": cfg["n"],
                "T": s["requested"],
                "reached": s["reached"],
                "chi": cfg["cap"],
                "work": cfg["work"],
                "mesh": cfg["mesh"],
                "complete": s["requested"] == s["reached"],
                "steps": s["steps"],
                "stages": len(stages),
                "score_scope": s["scored"],
                "peak_lower": s["peak_lower"],
                "peak_upper": s["peak_upper"],
                "end_upper": s["endpoint_upper"],
                "peak_time": max(
                    (a for a in p if "signed_upper" in a),
                    key=lambda a: a["signed_upper"],
                )["t"],
                "max_dimension": max((k["dimension"] for k in stages), default=0),
                "max_decoded_bond": max((k["decoded_bond"] for k in stages), default=0),
                "krylov_iterations": sum(k["iterations"] for k in stages),
                "matvecs": sum(k["matvecs"] for k in stages),
                "streamed_stages": sum(
                    k.get("source_method", "direct") == "direct" for k in stages
                ),
                "compressed_source_stages": sum(
                    k.get("source_method", "direct") != "direct" for k in stages
                ),
                "max_source_radius": max(
                    (k.get("source_abs_radius", 0.0) for k in stages), default=0.0
                ),
                "seconds": s["elapsed"],
                "rss_mib": s["peak_rss_mib"],
                "offline_seconds": s["offline_seconds"],
                "issue": s["issue"],
            }
        )
    save("pump_summary.csv", cases)
    save("pump_compression.csv", clocks)
    save("pump_certification.csv", guards)
    print(
        len(cases),
        "physical cases,",
        len(clocks),
        "rank checks,",
        len(guards),
        "gated cases",
    )


if __name__ == "__main__":
    main()
