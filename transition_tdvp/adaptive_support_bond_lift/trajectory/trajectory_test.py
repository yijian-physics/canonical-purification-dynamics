"""Observer and protocol regression tests on archived checkpoints."""

from copy import deepcopy
import pytest

from . import campaign as c
from . import audit as a
from ...context_corrected_lift.trajectory.audit import assess


def test_inventory_and_matching():
    jobs = [list(c.jobs(t)) for t in ("base", "joint", "controls")]
    assert list(map(len, jobs)) == [40, 48, 7]
    combined = [k for group in jobs for k in group]
    assert len(set(combined)) == 95
    assert sum(len(c.baths(t, v)) for _, v in c.CASES for t in c.clocks(v)) == 184
    assert sum(len(c.baths(t, 0.5)) for t in c.clocks(0.5)[:3]) == 15
    for i, producer, method in combined:
        if method != "own":
            assert combined.index((i, producer, "own")) < combined.index((i, producer, method))


def test_compression_and_exact_action():
    job = a.read(c.OUT, 4, "46", "own")
    row = next(r for r in job["A"] if r["op"] == "mix")
    a.verify(row, 7, "46")
    for updates in [dict(cut_distance=0.2), dict(best=1), dict(split_rank=33), dict(history=1e5)]:
        with pytest.raises(AssertionError):
            a.verify({**row, **updates}, 7, "46")


def test_digest_identity():
    own = a.read(c.OUT, 0, "46", "own")["branches"][0]
    cold = a.read(c.OUT, 0, "46", "cold")["branches"][0]["probe"]
    a.probe(cold, own, 5, "46", False)
    with pytest.raises(AssertionError):
        a.probe({**cold, "digest": "mismatch"}, own, 5, "46", False)
    with pytest.raises(AssertionError):
        a.probe(cold, own, 5, "46", True)


def test_history_and_guard():
    def item(e):
        return dict(op="mix", error=e)

    rows = [("A", [item(0), item(a.LIMIT - a.GUARD)]), ("P", [item(0)])]
    r = assess(rows)
    assert (r["status"], r["first"]) == ("inconclusive", "A")
    rows[0][1][1]["error"] = 0.02
    r = assess(rows)
    assert (r["status"], r["first"]) == ("loss", "A")


def test_tier_and_context():
    job = a.read(c.OUT, 4, "joint", "own")
    row = next(r for r in job["A"] if r["op"] == "mix" and len(r["meta"]["trials"]) > 1)
    a.verify(row, 7, "joint")
    bad = deepcopy(row)
    bad["meta"]["cuts"][0]["cap"] = 1
    with pytest.raises(AssertionError):
        a.verify(bad, 7, "joint")
    bad = deepcopy(row)
    rejected = next(t for t in bad["meta"]["trials"] if not t["selected"])
    rejected["r"] = 7
    with pytest.raises(AssertionError):
        a.verify(bad, 7, "joint")


def test_thresholds():
    scores = [
        dict(arm=arm, method="own", n=7, V=4, t=i, p=0, status="pass", first="", loss4=0)
        for arm in c.PRIMARY
        for i in range(184)
    ]
    assert a.decision(scores)["passed"]
    for r in scores:
        if r["t"] < 9 and r["arm"] == "joint":
            r.update(status="loss", first="B")
    assert a.decision(scores)["passed"]
    for r in scores:
        if r["t"] == 9 and r["arm"] == "joint":
            r.update(status="budget", first="P")
    assert not a.decision(scores)["passed"]
