"""Regression tests for cold comparisons, holdouts and observer identities."""

from copy import deepcopy
import gzip, json
import numpy as np
import pytest
from . import campaign, audit
from .baseline import src, Adaptive
from .observer import compare, published
from ...adaptive_support_bond_lift.isolated.audit import grade


def test_unseen_physics_and_seeds():
    cases = list(campaign.inventory())
    reserved = list(campaign.holdout())
    assert cases[830:] == reserved
    assert len(set(r[:4] for r, s in reserved)) == len(reserved) == 72
    assert {r[:4] for r, s in reserved}.isdisjoint(r[:4] for r, s in cases[:830])
    assert [s for r, s in reserved] == [612980 + i if i % 2 else None for i in range(72)]
    assert sum(campaign.ablate(r) for r, s in cases) == 84


def test_match_only_geometry():
    a = Adaptive(7)
    b = campaign.Matched(7)
    assert a.p == b.p and a.p.cap == 128 and b.p.cut == 2.0e-5
    assert b.first(2, 2) == (6, 6) and b.more({}) is None
    assert b.clock == a.clock and b.mem == a.mem


def test_gauge_and_basis_invariance():
    # A published moving probe, plus an independent conjugation of the whole
    # map and preparation. There is no call to the candidate under test here.
    row = (7, 1.2, 0.8, 0.0, "high")
    result = []
    for seed in (None, 9985):
        y, j, ops, _, refs = src.prepare(row, seed)
        ref = src.Observer(row, j, ops, y, refs)
        geo = compare(ref, y, j, ops, published)
        z = geo["adaptive"]
        assert geo["exterior"] < 1e-9 and abs(geo["best"] - ref.windows["6"]["d"]) < 1e-10
        assert z["training"] < 0.01 and z["outside"] > 0.01 and z["pre"] > 0.01
        result.append([z[k] for k in ("training", "outside", "target", "pre", "numerical")])
    np.testing.assert_allclose(result[0], result[1], atol=1e-9, rtol=1e-8)


def test_guard_and_deadline():
    m = dict(
        status="complete", trace=[[0.0, 0.0], [0.03, 0.011], [0.125, 0.0001]], rss=32, seconds=1.0
    )
    assert grade(m, 4.0, 2e-6)[0] == "loss"
    m["trace"][1][1] = 0.009999
    assert grade(m, 4.0, 2e-6)[0] == "uncertain"
    m["trace"][1][1] = 0.008
    assert grade(m, 4.0, 2e-6)[0] == "pass"
    m["seconds"] = 4.1
    assert grade(m, 4.0, 2e-6)[0] == "time"


def test_tamper_checks():
    with gzip.open(audit.CALLS, "rt") as f:
        row = next(x for x in map(json.loads, f) if x["row"][-1] == "holdout")
    block = row["fixed"]
    audit.observer(block["gauge"], row["windows"], block["calls"])
    for field in ("outside", "training", "pre", "cross", "missed"):
        changed = deepcopy(block["gauge"])
        changed["joint"][field] += 0.03
        with pytest.raises(AssertionError):
            audit.observer(changed, row["windows"], block["calls"])
    m = deepcopy(block["calls"]["joint"])
    assert audit.score(row, "fixed", "joint", m)["chosen_r"] == 6
    m["cuts"][0]["rank"] = 129
    with pytest.raises(AssertionError):
        audit.score(row, "fixed", "joint", m)
