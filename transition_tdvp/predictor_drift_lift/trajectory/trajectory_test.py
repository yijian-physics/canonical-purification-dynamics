"""Connected observer controls on independent baseline jobs and synthetic paths."""

from copy import deepcopy
import pytest

from . import campaign as c
from . import audit as a
from ...context_corrected_lift.trajectory.audit import assess


def test_inventory():
    stages = [list(c.jobs(stage)) for stage in ("base", "joint", "controls")]
    assert list(map(len, stages)) == [40, 64, 2]
    jobs = [job for phase in stages for job in phase]
    assert len(set(jobs)) == 106
    assert sum(len(c.baths(t, v)) for _, v in c.CASES for t in c.clocks(v)) == 184
    for i, producer, method in jobs:
        if method != "own":
            assert jobs.index((i, producer, "own")) < jobs.index((i, producer, method))
    assert all((5, arm, "own") in jobs for arm in c.CONTROLS)


def test_exact_signed_measurements():
    job = a.read(c.OUT, 4, "adaptive", "own")
    row = next(r for r in job["A"] if r["op"] == "mix")
    a.legacy.verify(row, 7, a.budget_arm("adaptive"))
    for changes in [
        dict(cut_distance=0.2),
        dict(best=1),
        dict(split_rank=129),
        dict(history=10**5),
    ]:
        with pytest.raises(AssertionError):
            a.legacy.verify({**row, **changes}, 7, "joint")


def test_shared_probe_input():
    own = a.read(c.OUT, 0, "adaptive", "own")["branches"][0]
    for method in ["ranked", "cold"]:
        trial = a.read(c.OUT, 0, "adaptive", method)["branches"][0]["probe"]
        arm = a.budget_arm("adaptive" if method == "cold" else method)
        a.legacy.probe(trial, own, 5, arm, False)
        with pytest.raises(AssertionError):
            a.legacy.probe({**trial, "digest": "invalid"}, own, 5, arm, False)
        with pytest.raises(AssertionError):
            a.legacy.probe(trial, own, 5, arm, True)


def test_per_prefix_guard_and_stage():
    spin = [dict(op="A", error=0.0)]
    layer = [dict(op="mix", error=a.LIMIT - a.GUARD), dict(op="endpoint", error=0.001)]
    probe = [dict(op="mix", error=0.0)]
    seq = [("A", spin), ("B", layer), ("P", probe)]
    assert assess(seq)["status"] == "inconclusive"
    layer[0]["error"] = 0.02
    s = assess(seq)
    assert (s["status"], s["first"], s["index"]) == ("loss", "B", 0)
    spin[0]["error"] = 0.012
    assert assess(seq)["first"] == "A"


def test_tier_and_rejected_query():
    job = a.read(c.OUT, 4, "adaptive", "own")
    row = next(r for r in job["A"] if r["op"] == "mix" and len(r["meta"]["trials"]) > 1)
    a.legacy.verify(row, 7, "joint")
    bad = deepcopy(row)
    bad["meta"]["cuts"][0]["cap"] = 1
    with pytest.raises(AssertionError):
        a.legacy.verify(bad, 7, "joint")
    bad = deepcopy(row)
    rejected = next(t for t in bad["meta"]["trials"] if not t["selected"])
    rejected["r"] = 7
    with pytest.raises(AssertionError):
        a.legacy.verify(bad, 7, "joint")


def test_history_height():
    job = a.read(c.OUT, 4, "adaptive", "own")
    rows = [r for r in job["A"] if "defect" in r][:18]
    a.feedback_path(rows, "adaptive", 7)
    bad = deepcopy(rows)
    next(r for r in bad if "feedback" in r)["feedback"]["age"] = 5
    with pytest.raises(AssertionError):
        a.feedback_path(bad, "adaptive", 7)
    with pytest.raises(AssertionError):
        a.feedback_path(rows[1:], "adaptive", 7)


def test_decision_rules():
    scores = [
        dict(
            arm=arm,
            method="own",
            n=n,
            V=v,
            t=t,
            p=p,
            status="pass",
            first="",
            loss4=0,
            max_loss4=0,
            common_peak=0.0,
            A=1.0,
            B=0.0,
            probe=0.0,
        )
        for arm in a.ACTIVE
        for n, v in c.CASES
        for t in c.clocks(v)
        for p in c.baths(t, v)
    ]
    assert a.decision(scores)["passed"]
    current = [r for r in scores if r["arm"] == "joint"]
    for r in current[:9]:
        r.update(status="loss", first="B")
    assert a.decision(scores)["passed"]
    current[9].update(status="budget", first="P")
    assert not a.decision(scores)["passed"]
    current[9].update(status="pass", first="", probe=17.0)
    assert not a.decision(scores)["passed"]


def test_internal_feedback():
    job = a.read(c.OUT, 5, "joint", "own")
    gates = [r for r in job["A"] if "defect" in r]
    k = next(i for i, r in enumerate(gates) if r.get("feedback", {}).get("internal"))
    prefix = gates[: k + 1]
    a.feedback_path(prefix, "joint", 7)
    for pos, key, val in [
        (-1, "prior", 1.0),
        (-1, "transported_rank", 33),
        (-2, "bytes", 1),
        (-1, "internal", False),
    ]:
        bad = deepcopy(prefix)
        bad[pos]["feedback"][key] = val
        with pytest.raises(AssertionError):
            a.feedback_path(bad, "joint", 7)


def test_warm_swap():
    from .warm import audit, ARMS, TIMES

    rows = audit()
    assert len(rows) == 48
    for producer in c.BASE:
        for t in TIMES:
            batch = [r for r in rows if (r["t"], r["producer"]) == (t, producer)]
            assert {r["arm"] for r in batch} == set(ARMS)
            assert len({r["incoming"] for r in batch}) == 1
