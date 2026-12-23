"""Secondary rank-budget sensitivity on the interacting 17-site A prefix."""

import argparse
import csv
import gzip
import json
import math
from dataclasses import replace
from pathlib import Path

from ..compact_siip.adaptive import Policy
from .crossing import OUT, anchors, candidate, save
from .crossing_reference import strang

BASE = OUT / "stress_candidate_17_0.5_0"
DATA = Path(__file__).with_name("rank_data")
LIMITS = {8: 50.0, 16: 90.0}


def run(cap):
    directory = DATA / f"cap{cap}"
    directory.mkdir(exist_ok=True, parents=True)
    clocks = anchors(17, 1.2)
    (directory / "clocks.json").write_text(json.dumps(clocks, indent=2) + "\n")
    candidate(
        17, 0.5, replace(Policy(), cap=cap), "rank", 0, 1.2, LIMITS[cap], True, 9.0, directory, 0
    )


def check(directory, cap, budget):
    clocks = anchors(17, 1.2)
    assert 0.2 in clocks and clocks[-1] == 1.2
    if cap in LIMITS:
        assert json.loads((directory / "clocks.json").read_text()) == clocks
    assert json.loads((directory / "policy.json").read_text()) == vars(replace(Policy(), cap=cap))
    assert (directory / "sources.json").read_bytes() == (BASE / "sources.json").read_bytes()
    with (directory / "summary.csv").open() as f:
        (summary,) = csv.DictReader(f)
    with gzip.open(directory / "steps.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    with gzip.open(directory / "calls.csv.gz", "rt") as f:
        (call,) = csv.DictReader(f)
    assert int(summary["n"]) == 17 and float(summary["V"]) == 0.5
    assert float(summary["until"]) == float(call["time_id"]) == 1.2
    assert float(summary["seconds_budget"]) == budget
    assert call["backend"] == "open+coupled" and int(call["solves"]) > 0
    assert call["phase_id"] == "A" and int(call["n_site"]) == 17
    assert summary["status"] == call["status"] and summary["passed"] == "False"
    assert len(rows) == 1 + int(summary["accepted"]) == 1 + int(call["accepted"])
    ts = [float(r["t"]) for r in rows]
    assert ts[0] == 0.0 and ts[-1] == float(summary["reached"]) <= 1.2
    assert all(b > a for a, b in zip(ts, ts[1:]))
    assert all(t in ts for t in clocks if t <= ts[-1])
    elapsed = 0.0
    uppers = []
    for i, (t, row) in enumerate(zip(ts, rows)):
        assert row["phase"] == "A" and int(row["k"]) == -1 and int(row["idx"]) == i
        assert row["quality"] == "split bound"
        assert 1 <= int(row["bond"]) == max(map(int, row["ranks"].split())) <= cap
        assert len(row["ranks"].split()) == 16
        if i:
            assert row["backend"] == ("open" if i == 1 else "coupled")
            assert elapsed < float(row["elapsed_s"]) <= float(summary["a_s"])
            elapsed = float(row["elapsed_s"])
        _, radius = strang(17, 0.5, t)
        assert math.isclose(radius, float(row["delta"]), rel_tol=1e-13)
        e = float(row["error"])
        assert math.isfinite(e) and e >= 0.0
        uppers.append(e + radius)
    assert math.isclose(max(uppers), float(summary["upper"]), rel_tol=1e-13)
    assert math.isclose(max(float(r["error"]) for r in rows), float(summary["a_peak"]))
    assert float(summary["a_final"]) == float(rows[-1]["error"])
    assert float(summary["first_loss"]) == next(t for t, upper in zip(ts, uppers) if upper >= 0.01)
    assert summary["loss_kind"] == "uncertain"
    print(f"cap {cap}: {len(rows) - 1} accepted, through {ts[-1]}, {summary['status']}")
    return dict(zip(ts, rows))


def audit(build=False):
    runs = {cap: check(DATA / f"cap{cap}", cap, budget) for cap, budget in LIMITS.items()}
    runs[80] = check(BASE, 80, 180.0)
    rows = []
    for t, base in runs[80].items():
        err = float(base["error"])
        for cap, history in runs.items():
            if t not in history:
                continue
            row = history[t]
            e = float(row["error"])
            d = float(row["delta"])
            rows.append(
                {
                    "t": t,
                    "cap": cap,
                    "bond": row["bond"],
                    "error": e,
                    "radius": d,
                    "upper": e + d,
                    "score_minus_cap80": e - err,
                    "compression": row["compression"],
                    "elapsed_s": row["elapsed_s"],
                }
            )
    assert all(0.01 in run and max(runs[80]) in run for run in runs.values())
    path = DATA / "matched.csv"
    if build:
        save(path, rows)
    with path.open() as f:
        assert list(csv.DictReader(f)) == [{k: str(v) for k, v in row.items()} for row in rows]
    print("Matched", len(rows), "rows on the primary accepted clocks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--cap", type=int, choices=LIMITS)
    group.add_argument(
        "--build", action="store_true", help="Regenerate the comparison after both runs"
    )
    args = p.parse_args()
    if args.cap:
        run(args.cap)
    else:
        audit(args.build)
