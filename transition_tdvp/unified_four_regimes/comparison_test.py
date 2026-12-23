"""Tests independent of the measured timing magnitudes."""

from types import SimpleNamespace
import numpy as np
import pytest

from . import audit, figure, run as r
from .physical import CASES, HERE, JS, TC, probability, read, start, load_input, digest


@pytest.mark.parametrize("t", [0.01, TC])
@pytest.mark.parametrize("j", JS)
def test_maps(j, t):
    p = probability(t)
    u = audit.channel_check(j, p)
    if t == TC:
        assert u == 20 and p == 0.5
    else:
        assert abs(u - 0.01) > 1.0e-5
    np.testing.assert_allclose(sum(a.conj().T @ a for a in r.kraus(p)), np.eye(8), atol=1.0e-14)


def test_windows_and_thresholds():
    geometry = read(HERE / "geometry.json")
    assert [start(9, j, 3, 6) for j in JS] == [0, 1, 3, 3]
    for case in CASES:
        audit.validate_observations(case, geometry[case])
        for w in (4, 6):
            obs = [i for i, g in enumerate(geometry[case], 1) if g[str(w)]["loss"] >= 0.1]
            assert obs == ([] if case in "ac" else [2, 3] if w == 4 else [2])


def test_paired_order():
    jobs = list(r.schedule())
    for c in CASES:
        z = [q["method"] for q in jobs if q["case"] == c]
        assert z == ["lift", "siip", "siip", "lift"] * 2


def test_signed_error():
    y = load_input("a")
    target = r.matrix(y)
    assert abs(r.score(y, -target)["raw"] - 2.0) < 1e-10


def test_full_controller_and_timing(monkeypatch, tmp_path):
    # An exact sign flip at k=1 has zero density defect. Carry it into k=2,
    # then recover. The first failure must still determine the final grade.
    clock = [0.0]
    events = []
    y = [np.array([1.0, 0.0, 0.0, 0.0], complex).reshape(1, 4, 1) for _ in range(9)]
    root = r.matrix(y)

    def load(key):
        clock[0] += 20
        return y

    class Controller:
        width = 5
        p = SimpleNamespace(cap=32, cut=3e-5)
        m = 20
        adapt = carry = True
        reg = 1e-8
        eps = 3e-5
        small = 4e-5
        memory = None

        def __init__(self, x, params):
            clock[0] += 3
            self.history = []
            self.y = SimpleNamespace(tensors=x)

        def channel(self, j, d, k):
            clock[0] += 2
            seen = len(self.history)
            assert j == 2 * seen and d == 3
            if seen == 1:
                assert self.y.tensors[0][0, 0, 0] == -1
            if seen < 2:
                self.y.tensors = [-self.y.tensors[0], *self.y.tensors[1:]]
            self.history.append(dict(left=start(9, j, 3, 5), width=5))
            events.append(j)

    def trajectory(c):
        assert events == list(JS)
        clock[0] += 30
        return [root] * 5

    for name, fn in dict(
        Local=Controller,
        convert=Controller,
        load_input=load,
        trajectory=trajectory,
        perf_counter=lambda: clock[0],
    ).items():
        monkeypatch.setattr(r, name, fn)
    r.measure(next(r.schedule()), tmp_path)
    q = read(tmp_path / "logs/a1-lift.json")
    assert [m["elapsed"] for m in q["calls"]] == [5, 7, 9, 11]
    assert q["common_load"] == 20 and q["observer"] == 30 and q["wall"] == 11
    assert q["first_failure"] == 1 and not q["passed"]
    assert q["calls"][-1]["check"]["raw"] == 0 and q["calls"][-1]["diagnostic"]


def test_trial_archive():
    rows, summary = audit.tables()
    assert len(rows) == 16 and len(summary) == 8
    assert all(
        s["first_miss"] == (2 if s["case"] in "bd" and s["method"] == "lift" else None)
        for s in summary
    )


def test_figure():
    rows = figure.read()
    fig, axes = figure.build(rows)
    try:
        assert len(fig.axes) == 12
        figure.verify(axes, rows)
    finally:
        figure.plt.close(fig)
