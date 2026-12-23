"""Regression checks independent of the solver and grading routines."""

import pytest

from .control_audit import audit, table
from .design import CONTROL, OUT, RETEST


def test_archived_depth_outcomes():
    rows = [
        r
        for r in table(CONTROL / "summary.csv")
        if r["run"].startswith("hold-") and r["depth"] == "5"
    ]
    assert len(rows) == len(RETEST) == 15 and {r["run"][5:] for r in rows} == set(RETEST)
    assert sum(r["status"] == "pass" for r in rows) == 12
    assert {r["run"][5:]: r["first_miss"] for r in rows if r["status"] != "pass"} == {
        "s9d-5": "19",
        "z9a": "18",
        "r13c": "23",
    }


def test_control_replays():
    counts = audit(full=False)
    assert counts["development and split arms"] >= 8
    assert counts["development and split hashes"] >= 2 * (20 + 25 + 25 + 100)


@pytest.mark.parametrize(
    "name,percent,first",
    [
        ("s11c-5", (1.164, 3.510), (23, 10)),
        ("s11c-20", (1.443, 6.213), (68, 16)),
    ],
)
def test_accumulation_at_fixed_endpoint(name, percent, first):
    rows = {r["method"]: r for r in table(OUT / "summary.csv") if r["run"] == name}
    for m, p, k in zip(("lift", "siip"), percent, first):
        r = rows[m]
        assert r["status"] == "miss" and r["complete"] == "1" and int(r["miss"]) == k
        assert round(100 * float(r["final"]), 3) == p


def test_threshold_crossings_and_prefixes():
    failed = set()
    for r in table(OUT / "per_map.csv"):
        arm = r["run"], r["method"], r["tag"]
        raw = float(r["raw"])
        radius = float(r["radius"])
        assert raw >= 0 and radius >= 0
        point = (
            "pass"
            if raw + radius + 2.0e-6 < 0.01
            else "miss"
            if raw - radius - 2.0e-6 >= 0.01
            else "uncertain"
        )
        assert r["point"] == point
        assert int(r["diagnostic"]) == (arm in failed)
        assert int(r["first"]) == (arm not in failed and point != "pass")
        if point != "pass":
            failed.add(arm)
        assert (r["prefix"] == "pass") == (arm not in failed)
