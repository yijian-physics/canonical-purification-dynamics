"""Cold rerun checks use immutable predecessor data and no live solver calls."""

from copy import deepcopy
import gzip
import json
import pytest

from . import audit, campaign


def sample():
    with gzip.open(campaign.archive.CALLS, "rt") as f:
        return json.loads(next(f))


def replay(r):
    return dict(
        **{key: r[key] for key in ("i", "row", "seed", "digest", "margin", "windows", "inputs")},
        arm="previous",
        source=["unchanged"],
        rss=r["auto"]["rss"],
        cost=r["auto"]["prep"],
        observer=r["auto"]["observer"],
        method=r["auto"]["calls"]["joint"],
    )


def check(r, v):
    return audit.check_record(r, v, "previous", ["unchanged"])


def test_hash_and_window_tamper():
    r = sample()
    v = deepcopy(replay(r))
    assert check(r, v)["stage"] == "rerun"
    for key in ("source", "digest", "row", "seed", "margin"):
        with pytest.raises(AssertionError):
            check(r, dict(v, **{key: "changed"}))
    v["windows"]["4"]["L"] += 0.001
    with pytest.raises(AssertionError):
        check(r, v)


def test_time_and_grade():
    r = sample()
    v = deepcopy(replay(r))
    assert check(r, v)["status"] == "pass"
    v["method"]["seconds"] = 8.0001
    assert check(r, v)["status"] == "time"


def test_gate_tamper():
    r = sample()
    v = deepcopy(replay(r))
    m = v["method"]
    m["feedback"]["accepted"] = True
    with pytest.raises(AssertionError):
        check(r, v)
    m["feedback"]["accepted"] = False
    m["bill"]["rejected_s"] += 1
    with pytest.raises(AssertionError):
        check(r, v)
    m["bill"]["rejected_s"] -= 1
    m["cuts"][0]["rank"] += 1
    with pytest.raises(AssertionError):
        check(r, v)


def test_protocol():
    cases = list(campaign.prev.inventory())
    assert len(cases) == len(set(cases)) == 902
    assert cases[:2] == [((9, 0.0, 0.2, p, "main"), None) for p in (0.0, 0.05)]
    assert sum(r[-1] == "main" for r, s in cases) == 576
    assert sum(r[-1] == "join" for r, s in cases) == 20
    assert [(r[0], r[-1]) for r, s in cases[830:]] == [(7, "holdout")] * 72


def test_regression_classification():
    six = dict(width=6, chosen_r=6, pre=0.011, status="loss")
    halo = dict(width=6, chosen_r=8, pre=0.005, status="pass")
    pair = dict(adaptive_archive=halo, joint_archive=six)
    assert audit.drop(pair) and audit.changed(pair)
    pair["joint_archive"] = dict(six, status="pass")
    assert audit.drop(pair) and not audit.changed(pair)
    pair["joint_archive"] = dict(halo, status="loss")
    assert not audit.drop(pair) and audit.changed(pair)


def test_frozen_escalation():
    # Recompute a real proposal's score after modifying a diagnostic
    # or suppressing an expected halo. This never instantiates a solver.
    with gzip.open(audit.CALLS, "rt") as f:
        rec = next(
            r["sweep"]
            for r in map(json.loads, f)
            if r["sweep"]["method"].get("trials", [{}])[0].get("mass_risk", 0) > 0.003
            and r["sweep"]["method"]["chosen_r"] == 8
        )
    m = rec["method"]
    audit.context(rec, m)
    copy = deepcopy(m)
    copy["trials"][0]["mass_risk"] += 0.01
    with pytest.raises(AssertionError):
        audit.context(rec, copy)
    copy = deepcopy(m)
    copy["trials"] = copy["trials"][:1]
    with pytest.raises(AssertionError):
        audit.context(rec, copy)
