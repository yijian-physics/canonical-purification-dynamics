"""Ensure the comparison covers the new data and its expected inventories."""

from .audit import verify


def test_replay_inventory():
    rows = verify()
    good = [r for r in rows if r["status"] == "pass"]
    bad = [r for r in rows if r["status"] == "historical failure"]
    assert len(good) == 39 and sum(r["endpoints"] for r in good) == 1215
    assert len(bad) == 2 and sum(r["endpoints"] for r in bad) == 144
    assert all(r["max_difference"] == 0 for r in rows)
