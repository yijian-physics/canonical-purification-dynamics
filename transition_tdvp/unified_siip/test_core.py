"""Regression checks for relative solves, adaptive steps and rejected state reuse."""

from dataclasses import replace
import numpy as np
import pytest
from .solver import SolverConfig, solve
from .adaptive import Config, evolve


@pytest.mark.parametrize("scale", [1.0, 1e-80, 1e80])
def test_indefinite_singular_relative_solve(scale):
    a = scale * np.diag([-3.0, 0.0, 1.0, 4.0])
    b = scale * np.array([1.0, 0.0, 2.0, -1.0])
    x, record = solve(lambda v: a @ v, b, config=SolverConfig(iterations=8, rtol=1e-10))
    np.testing.assert_allclose(a @ x, b, rtol=1e-9, atol=abs(scale) * 1e-12)
    assert record["converged"] and x[1] == 0


def test_incompatible_source_reports_original_residual():
    a = np.diag([0.0, 1.0])
    x, r = solve(lambda v: a @ v, np.ones(2), config=SolverConfig(iterations=6))
    assert not r["converged"]
    assert r["relative_residual"] >= 1 / np.sqrt(2) - 1e-12
    assert np.isfinite(x).all()


class Rotation:
    lawson = False

    def initial(self):
        return np.array([1.0, 0.0])

    def force(self, x, t, cap, work, solver_cfg, prior):
        return np.array([-x[1], x[0]]), {}

    def add(self, x, y, c=1.0):
        return x + c * y

    def scale(self, x, c):
        return c * x

    def norm(self, x):
        return np.linalg.norm(x)

    def distance(self, x, y):
        return np.linalg.norm(x - y)

    def retract(self, x, cap):
        return x / np.linalg.norm(x), 0.0

    def bond(self, x):
        return 1

    def positivity(self, x):
        return {"negative": 0.0}


def test_adaptive_time_convergence_and_rejected_state():
    cfg = Config(opening=0.0, atol=1e-7, step=0.4, max_dt=0.8, cap=1, max_cap=1)
    records = list(evolve(Rotation(), 1.0, cfg))
    last = records[-1]
    assert (
        last[0] == 1.0 and np.linalg.norm(last[1] - [np.cos(1.0), np.sin(1.0)]) < 3e-6
    )
    current = records[0][1]
    assert any(not z["accepted"] for _, _, z in records)
    for _, x, z in records:
        if not z["accepted"]:
            assert x is current
        else:
            current = x


def test_linearly_propagated_frame_matches_rotation():
    class Linear(Rotation):
        lawson = True

        def linear(self, x):
            return np.array([-x[1], x[0]])

        def propagate(self, x, h):
            a, b = np.cos(h), np.sin(h)
            return np.array([a * x[0] - b * x[1], b * x[0] + a * x[1]])

    last = list(evolve(Linear(), 1.0, Config(opening=0.0, step=0.2, max_dt=0.5)))[-1]
    assert last[0] == 1.0
    np.testing.assert_allclose(last[1], [np.cos(1.0), np.sin(1.0)], atol=1e-14)


def test_conditional_positivity_rollback_and_disable():
    class Negative(Rotation):
        def positivity(self, x):
            return {"negative": 1.0}

    c = Config(opening=0.0, max_steps=3, seconds=3)
    rows = list(evolve(Negative(), 0.02, c))
    assert rows[-1][0] == 0.0 and rows[-1][2]["stopped"]
    assert list(evolve(Negative(), 0.02, replace(c, positivity=False)))[-1][0] == 0.02


def test_maximum_bond_can_retry_a_smaller_step():
    class Cut(Rotation):
        def retract(self, x, cap):
            return x / np.linalg.norm(x), float(abs(np.linalg.norm(x) - 1))

    cfg = Config(opening=0.0, atol=1e-5, step=0.3, cap=1, max_cap=1)
    rows = list(evolve(Cut(), 0.05, cfg))
    assert rows[-1][0] == 0.05 and any(
        r["reason"] == "compression at maximum bond"
        for _, _, r in rows
        if not r["accepted"]
    )


def test_requested_checkpoints_close_without_roundoff_underflow():
    cfg = Config(opening=0.0, atol=1e-4, step=0.003)
    rows = list(evolve(Rotation(), 0.03, cfg, checkpoints=(0.01, 0.02)))
    assert rows[-1][0] == 0.03
    assert {0.0, 0.01, 0.02, 0.03}.issubset({t for t, _, r in rows if r["accepted"]})


def test_temporal_rejection_precedes_permanent_bond_growth():
    class Cut(Rotation):
        def retract(self, x, cap):
            return x / np.linalg.norm(x), float(abs(np.linalg.norm(x) - 1))

    cfg = Config(opening=0.0, atol=1e-7, step=0.5, cap=1, max_cap=4)
    iterator = evolve(Cut(), 1.0, cfg)
    next(iterator)
    t, x, receipt = next(iterator)
    assert t == 0.0 and not receipt["accepted"]
    assert receipt["reason"] == "time error before bond growth"
    assert next(iterator)[2]["cap"] == 1
    original = evolve(Cut(), 1.0, replace(cfg, time_first=False))
    next(original)
    assert next(original)[2]["reason"] == "increase bond"


def test_incoming_negative_probe_stops_instead_of_futile_halving():
    class Negative(Rotation):
        def positivity(self, x):
            return {"negative": 0.002}

    cfg = Config(opening=0.0, positivity_tol=0.001)
    rows = list(evolve(Negative(), 0.01, cfg))
    assert len(rows) == 2 and rows[-1][2]["stopped"]
    assert rows[-1][2]["reason"] == "incoming sign probe exceeds budget"
    assert (
        list(evolve(Negative(), 0.01, replace(cfg, positivity_tol=0.003)))[-1][0]
        == 0.01
    )


def test_cold_restart_preserves_physical_clock_and_state():
    cfg = Config(opening=0.0001, atol=1e-6, step=0.01)
    initial = np.array([np.cos(0.2), np.sin(0.2)])
    rows = list(
        evolve(Rotation(), 0.4, cfg, (0.1, 0.3), initial=initial, start_time=0.2)
    )
    assert rows[0][0] == 0.2 and rows[0][1] is initial
    assert rows[-1][0] == 0.4
    np.testing.assert_allclose(rows[-1][1], [np.cos(0.4), np.sin(0.4)], atol=1e-5)
    assert not any(r["kind"] == "opening" for _, _, r in rows)


def test_endpoint_force_reuse_preserves_steps_and_reduces_calls():
    class Counted(Rotation):
        calls = 0

        def force(self, *args):
            self.calls += 1
            return super().force(*args)

    cfg = Config(opening=0.0, step=0.03, max_dt=0.05, atol=1e-6)
    old, new = Counted(), Counted()
    old_rows = list(evolve(old, 0.2, cfg))
    new_rows = list(evolve(new, 0.2, replace(cfg, reuse_endpoint_force=True)))
    np.testing.assert_allclose(new_rows[-1][1], old_rows[-1][1], atol=1e-15)
    assert new.calls < old.calls
    assert (
        sum(s.get("reused", False) for _, _, r in new_rows for s in r.get("stages", []))
        == old.calls - new.calls
    )


def test_initial_override_cannot_silently_bypass_startup():
    with pytest.raises(ValueError):
        list(evolve(Rotation(), 0.1, Config(), initial=np.array([0.0, 1.0])))
