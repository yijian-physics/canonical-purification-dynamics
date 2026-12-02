"""Transactional behavior of the common trajectory driver."""

import numpy as np
import pytest

from ..unified_siip import adaptive


class LinearPath:
    def __init__(self, opening_receipt=None):
        self.opening_receipt = opening_receipt or {}
        self.retractions = 0

    def initial(self):
        return 0.0

    def open(self, t, cap, work):
        return t, self.opening_receipt

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        return 1.0, {"matvecs": 2}

    def retract(self, x, cap):
        self.retractions += 1
        return x, 0.125

    @staticmethod
    def bond(x):
        return 1

    @staticmethod
    def distance(x, y):
        return abs(x - y)

    @staticmethod
    def add(x, y, c=1.0):
        return x + c * y

    @staticmethod
    def scale(x, c):
        return x * c


def config(**kwargs):
    return adaptive.Config(
        cap=1, max_cap=1, step=0.25, adaptive_bond=False, positivity=False, **kwargs
    )


@pytest.mark.parametrize(
    "receipt,retractions,cut", [({"compression": 0.0}, 0, 0.0), ({}, 1, 0.125)]
)
def test_opening_uses_supplied_compression(receipt, retractions, cut):
    model = LinearPath(receipt)
    rows = list(adaptive.evolve(model, 0.25, config(opening=0.25)))
    assert model.retractions == retractions
    assert rows[-1][0] == rows[-1][1] == 0.25
    assert rows[-1][2]["compression"] == cut


def test_failed_stage_preserves_state_and_work(monkeypatch):
    model = LinearPath()
    force = model.force
    attempted = []

    def fail_once(x, t, cap, work, solver_cfg, prior=None):
        attempted.append(t)
        if len(attempted) == 6:
            raise np.linalg.LinAlgError("test stage failure")
        return force(x, t, cap, work, solver_cfg, prior)

    monkeypatch.setattr(model, "force", fail_once)
    rows = list(
        adaptive.evolve(model, 0.5, config(opening=0.0, reuse_endpoint_force=True))
    )
    t, x, failed = rows[2]
    assert t == x == rows[1][0] == 0.25 and not failed["accepted"]
    assert failed["stages"] == [
        {"reused": True, "iterations": 0, "matvecs": 0},
        {"matvecs": 2},
    ]
    assert failed["kind"] == "step" and failed["reason"] == "factorization failure"
    assert failed["detail"] == "test stage failure"
    assert failed["h"] == 0.25 and rows[3][2]["h"] == 0.125
    assert rows[3][2]["stages"][0]["reused"]
    assert rows[-1][0] == 0.5
    assert rows[-1][1] == pytest.approx(0.5)


def test_opening_can_recover_at_smaller_physical_time(monkeypatch):
    model = LinearPath({"compression": 0.0})

    def open_short(h, cap, work):
        if h > 0.125:
            raise np.linalg.LinAlgError("test opening failure")
        return h, model.opening_receipt

    monkeypatch.setattr(model, "open", open_short)
    rows = list(adaptive.evolve(model, 0.25, config(opening=0.25)))
    assert rows[1][0] == 0.0 and rows[1][2]["reason"] == "factorization failure"
    assert (
        rows[2][0] == 0.125
        and rows[2][2]["kind"] == "opening"
        and rows[2][2]["accepted"]
    )
    assert rows[-1][0] == 0.25


@pytest.mark.parametrize("limit", ["underflow", "attempts", "wall", "fixed"])
def test_failed_opening_respects_retry_limits(monkeypatch, limit):
    model = LinearPath()
    widths = []

    def failing(h, cap, work):
        widths.append(h)
        raise np.linalg.LinAlgError("singular opening")

    monkeypatch.setattr(model, "open", failing)
    settings = {"opening": 0.25}
    if limit == "attempts":
        settings["max_steps"] = 2
    elif limit == "wall":
        settings["seconds"] = 1.0
        ticks = iter([0.0, 2.0])
        monkeypatch.setattr(adaptive, "perf_counter", lambda: next(ticks))
    elif limit == "fixed":
        settings["adaptive_time"] = False
        with pytest.raises(np.linalg.LinAlgError, match="singular opening"):
            list(adaptive.evolve(model, 0.25, config(**settings)))
        assert widths == [0.25]
        return
    rows = list(adaptive.evolve(model, 0.25, config(**settings)))
    assert all(t == x == 0.0 for t, x, r in rows)
    assert all(r["reason"] == "factorization failure" for t, x, r in rows[1:-1])
    assert rows[-1][2]["stopped"]
    if limit == "underflow":
        assert rows[-1][2]["kind"] == "step underflow"
        assert len(widths) > 1
        np.testing.assert_array_equal(widths[1:], 0.5 * np.array(widths[:-1]))
    else:
        assert rows[-1][2]["kind"] == "budget"
        assert widths == ([0.25, 0.125] if limit == "attempts" else [0.25])
