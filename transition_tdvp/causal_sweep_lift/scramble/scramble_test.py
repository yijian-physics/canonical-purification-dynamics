"""Guard against omitted costs, mismatched inputs and false contact labels."""

from copy import deepcopy
import pytest
from . import audit
from .campaign import HERE, JOBS, old
from .candidate import identity


def first():
    return [next(old.read(HERE / (name + ".jsonl.gz"))) for name in ("base", "sweep")]


def test_inventory():
    assert len(set(JOBS)) == len(JOBS) == 108
    assert sum(len(audit.depths(g)) for g, *_ in JOBS) == 616
    assert sum(len(audit.depths(g)) for g, *_ in JOBS if g == "primary") == 240


def test_cold_guards():
    before, after = first()
    audit.verify_stage(before, after, "sweep", identity("sweep"))
    for k in ("setup_digest", "target_digest", "ops", "margin", "conversion"):
        bad = deepcopy(after)
        bad[k] = "0" * 64 if k.endswith("digest") else None
        with pytest.raises(AssertionError):
            audit.verify_stage(before, bad, "sweep", identity("sweep"))


def test_prefix_and_budget():
    before, _ = first()
    r = audit.arm(before, "ranked")
    assert r["status"] == "complete" and r["decision"] == "pass"
    bad = deepcopy(r)
    bad["steps"].insert(1, [r["steps"][1][0] / 2, 0.03])
    with pytest.raises(AssertionError):
        audit.prior.match(before, bad)
    over = dict(r, cost=4.001, total=before["prep"] + 4.001)
    with pytest.raises(AssertionError):
        audit.prior.match(before, over)
    audit.prior.match(before, dict(over, decision="budget"))


def test_queries():
    before, after = first()
    r = after["arms"][0]
    bad = deepcopy(r)
    bad["query_r"] = 1 + bad["query_r"]
    with pytest.raises(AssertionError):
        audit.prior.match(before, bad)
    for k in ["defect", "cut"]:
        bad = deepcopy(r)
        bad["entry"][k] += 0.002
        with pytest.raises(AssertionError):
            audit.prior.match(before, bad)


def test_rejected_contact():
    state = {"ops": [7]}
    q0 = dict(off=0, r=6)
    q1 = dict(off=0, r=8)
    assert not audit.contact(state, [q0])
    assert audit.contact(state, [q0, q1])
    assert not audit.contact(dict(ops=[8]), [q0, q1])


def test_transfer_encoding():
    t = dict(
        case="far9",
        detail={"input": dict(error=1e-14, tail=0.0), "goal": dict(error=1e-14, tail=0.0)},
        delta=0.0,
        fresh_conversion=1e-14,
    )
    audit.check_detail(t)
    t["detail"]["input"]["tail"] = 5e-7
    with pytest.raises(AssertionError):
        audit.check_detail(t)
