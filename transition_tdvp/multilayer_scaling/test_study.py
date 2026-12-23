"""Fast invariants, including actual workers on the archived physical interface."""

import inspect
import numpy as np
import pytest
from .config import JOBS, WEAK, DEPTH, GRID, read, events, split, effective
from . import grade, worker, driven, extended, compact
from ..unified_four_regimes import physical
from ..adaptive_local_lift.solver import start


def test_composition_and_projection():
    for q in (*GRID, 0.49, 0.5):
        T = np.array([[1 - q, q], [q, 1 - q]])
        for d in DEPTH:
            assert abs(np.linalg.matrix_power(T, d)[1, 0] - effective(q, d)) < 1.0e-14
            if q < 0.5:
                p = split(q, d)
                assert abs(np.linalg.matrix_power([[1 - p, p], [p, 1 - p]], d)[1, 0] - q) < 1.0e-14
            else:
                assert np.array_equal(T @ T, T)
                with pytest.raises(ValueError):
                    split(q, d)
    assert np.isfinite(worker.driver.exposure(0.5)[0])


def test_geometry_and_clock():
    assert tuple(GRID) == (0.0001, 0.00025, 0.0005, 0.001, 0.002, WEAK)
    for j in JOBS.values():
        m = j["n"] // 2
        agenda = list(events(j))
        steps = [x for x in agenda if x["kind"] == "map"]
        assert len(steps) == j["depth"] * m
        assert len(agenda) - len(steps) == int(j["drive"]) * (j["depth"] - 1)
        for k, x in enumerate(steps):
            assert (x["layer"], x["index"], x["k"], x["j"]) == (
                1 + k // m,
                1 + k % m,
                k + 1,
                2 * (k % m),
            )


def test_rotation_conjugates_whole_matrix():
    y = physical.load_input("c")
    matrix = driven.matrix(y)
    phase = np.ones(1)
    for i in range(len(y)):
        phase = np.kron(phase, np.ones(2) if i % 2 else np.exp(1j * np.pi * np.array([-1, 1]) / 8))
    truth = phase[:, None] * matrix * phase.conj()
    a = worker.convert(y, read(worker.POLICY)["new"])
    for ctrl in (None, a):
        z, info, _ = worker.rotate(y, ctrl)
        assert np.linalg.norm(driven.matrix(z) - truth) < 1e-10
        if ctrl:
            assert len(info["gates"]) == 5 and ctrl.carry


def test_four_entropies_and_zero_drift():
    t = JOBS["r9b"]["t"]
    obs = extended.Observer(9, 0.0, t)
    a, b = list(physical.trajectory("b"))[:2]
    r = obs.step(0, 0.5)
    for w in (3, 4, 5, 6):
        v = physical.geometry(a, b, 0, w, start(9, 0, 3, w))
        assert abs(v["loss"] - r[f"L{w}"]) <= r[f"e{w}"]
    assert not obs.step(0, 0.5)["change"]


def test_guard_and_sign():
    assert grade.assess(0.01 - grade.GUARD, 0)["point"] == "uncertain"
    assert grade.assess(0.00999, 0.00002)["point"] == "uncertain"
    assert grade.assess(0.00999, 0)["point"] == "pass"
    assert grade.assess(0.0101, 0)["point"] == "miss"
    o = extended.Observer(9, 0, 0.01)
    y = o.export()
    y[0] *= -1
    assert o.score(y)[0] > 1.99


@pytest.mark.parametrize("m", ["lift", "siip"])
def test_isolated_worker_and_cost_exclusion(tmp_path, monkeypatch, m):
    from .prepare import write_input
    from . import prepare

    def forbidden(*args, **kw):
        raise AssertionError("observer entered by worker")

    y = physical.load_input("a")
    monkeypatch.setattr(prepare, "OUT", tmp_path)
    write_input("common", y, extended.Observer(9, 0, 0.01))
    monkeypatch.setattr(worker, "OUT", tmp_path)
    monkeypatch.setattr(worker, "rawlog", lambda *args: tmp_path / "log.gz")
    monkeypatch.setattr(worker, "snap", lambda k, m, i: tmp_path / f"{i}.npz")
    for module, name in [
        (physical, "trajectory"),
        (physical, "load_input"),
        (grade, "grade"),
        (driven, "Observer"),
        (extended, "Observer"),
        (compact, "Observer"),
        (worker.solver, "orbit"),
    ]:
        monkeypatch.setattr(module, name, forbidden)
    original = worker.timed
    inside = []

    def timer(fn):
        inside.append(True)
        result = original(fn)
        inside.pop()
        return result

    monkeypatch.setattr(worker, "timed", timer)
    for name in ("load", "read", "save", "digest", "record"):

        def outside(*args, func=getattr(worker, name), **kw):
            assert not inside
            return func(*args, **kw)

        monkeypatch.setattr(worker, name, outside)
    sequence = list(events(dict(JOBS["r9a"], depth=2)))
    worker.run("blind", m, 1, 1, dict(source="common", opts={}, q=WEAK, events=sequence, limit=60))
    log = read(tmp_path / "log.gz")
    assert log["stop"] == "complete"
    assert log["calls"][4]["input"] == log["calls"][3]["output"]
    assert log["calls"][4]["mem_in"] == log["calls"][3]["mem_out"]
    assert abs(log["elapsed"] - log["setup"]["wall"] - sum(x["wall"] for x in log["calls"])) < 1e-10
    assert "effective(" not in inspect.getsource(worker.run)
