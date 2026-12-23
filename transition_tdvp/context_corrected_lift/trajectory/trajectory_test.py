"""Regression checks independent of the choice of held-out instances."""

import numpy as np
import pytest

from . import audit
from . import campaign as sim


def test_unrecoverable_first_miss_and_strict_guard():
    row = dict(error=0.01 - audit.GUARD, op="mix")
    result = audit.assess([("A", [row]), ("P", [dict(row, error=0.0)])])
    assert result["status"] == "inconclusive" and result["first"] == "A"
    row.update(error=0.02, before_cut=0.008)
    result = audit.assess([("B", [row]), ("P", [dict(row, error=0.0)])])
    assert result["first"] == "B" and result["flag"] == "cut crossing"
    assert result["status"] == "loss"


def test_missed_displacement_differs_from_new_gate_error():
    # A two-dimensional identity extension in a four-dimensional row space.
    x = np.eye(4)[:, [0]]
    z = np.eye(4)[:, [1]]
    old = sim.core.fit_unfolded(x, z)
    y = np.eye(4)[:, [2]]
    t = np.eye(4)[:, [3]]
    new = sim.core.fit_unfolded(y, t)
    r = sim.coverage(new, old, y, t)
    assert r["span"] == 2 and r["outside"] == 1
    assert abs(r["missed"] - np.sqrt(2)) < 1.0e-10
    assert r["v2_error"] > 1 and r["actual"] < 1.0e-10
    assert r["outside_err"] < 1.0e-10


def test_signed_and_imperfect_control():
    n = 5
    run = sim.create(n, "lift")
    run.y.tensors[0] = -run.y.tensors[0]
    before = sim.digest(run.y.tensors)
    out = sim.probe(n, 0.0, 0.0, 0.0, "lift", run.y.tensors)
    assert out["digest"] == before == sim.digest(run.y.tensors)
    assert out["inc_gap"] > 1.99 and out["negative"] > 0.99
    assert out["P"][0]["incremental"] > 1.99
    assert out["P"][0]["error"] > 1.99


def test_drop_a_split_or_query_breaks_audit():
    A, _ = sim.spin(5, 32.0, "lift")
    audit.check_A(A, 5, 32.0, "lift")
    with pytest.raises(AssertionError):
        audit.check_A(A[:3] + A[4:], 5, 32.0, "lift")
    r = next(u for u in A if "queries" in u)
    with pytest.raises(AssertionError):
        audit.verify(dict(r, r=5), 5)
    with pytest.raises(AssertionError):
        audit.verify(dict(r, missed=1.0), 5)


def test_bounded_history_prefix():
    # Two split blocks from the published calibration case.
    run = sim.create(5, "combined")
    a = x = sim.ref.rho(5, 64.0, 0.0)
    history = []
    for i, op in enumerate(sim.lift.strang(5, 64.0, 0.0025) * 2):
        r, a, x = sim.lift_step(run, op, a, x, i)
        audit.verify(r, 5)
        history.append(r)
    audit.check_feedback(history, True)
    f = next(r["feedback"] for r in history if r.get("feedback", {}).get("age"))
    f["age"] = 100
    with pytest.raises(AssertionError):
        audit.check_feedback(history, True)


def test_revision_uses_same_cold_call_and_changed_feedback_policy():
    from . import revision

    first = sim.create(5, "combined")
    second = revision.create(5, "combined")
    assert type(first) is not type(second)
    op = sim.mix(1, 2, 0.13)
    first.step(op)
    second.step(op)
    assert sim.digest(first.y.tensors) == sim.digest(second.y.tensors)
    assert second.history[-1]["feedback"]["reason"] == "cold"
    assert revision.affected("ranked", "combined")
    assert not revision.affected("fit", "own")


def test_diagnostic_ties():
    from .diagnostics import auc

    labels = [True, False, False, True]
    assert auc([0.0, 0.0, 0.0, 0.0], labels) == 0.5
    assert auc([2.0, 0.0, 1.0, 3.0], labels) == 1.0
    assert auc([1.0, 2.0, 3.0, 0.0], labels) == 0.0
    assert auc([1.0, 0.0], [True, True]) == ""
