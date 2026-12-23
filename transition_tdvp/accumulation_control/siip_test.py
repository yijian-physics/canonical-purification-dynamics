"""Numerical controls independent of benchmark trajectories and policy selection."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix_to_mpo, matrix
from ..study_b_prepared_siip.driver import exposure
from .siip import Controller, prediction, solver

X = np.array([[0.0, 1.0], [1.0, 0.0]])
Y = np.array([[0.0, -1j], [1j, 0.0]])
OPS = {0: X, 1: X}


def setup(weights):
    rho = np.kron(np.diag(weights), np.eye(4) / 4)
    return rho, matrix_to_mpo(np.sqrt(rho).astype(complex), 4).tensors


def dense(y):
    return matrix(solver.old.tt(y))


def square(a):
    w, v = np.linalg.eigh(a)
    return (v * np.sqrt(np.maximum(w, 0))) @ v.conj().T


@pytest.mark.parametrize(
    "p",
    [
        [1, 0, 0, 0],
        [0.9, 0.1, 0, 0],
        [0.1, 0.7, 0.2, 0],
        [0.001, 0.7, 0.298, 0.001],
        [0.1, 0.2, 0.3, 0.4],
    ],
)
@pytest.mark.parametrize("q", [0.002, 0.01])
@pytest.mark.parametrize("seed_only", [False, True])
def test_signed_root(p, q, seed_only):
    rho, y = setup(p)
    target = np.kron(np.kron(X, X), np.eye(4))
    expected = square((1 - q) * rho + q * target @ rho @ target)
    start = [a.copy() for a in y]
    kwargs = dict(budget="legacy", stopping="legacy") if seed_only else {}
    path, s = Controller(25, **kwargs).expose(y, OPS, exposure(q)[0])
    if seed_only and p == [0.1, 0.7, 0.2, 0]:
        # A single occupancy scalar missed the empty mode. No retry in this ablation.
        assert s["status"] == "unsafe numerical endpoint" and s["corrections"][-1] > 0.05
        assert (
            len(path) == 1
            and path[0][1] is y
            and all(np.array_equal(a, b) for a, b in zip(y, start))
        )
        return
    assert s["status"] == "complete" and s["backend"] == "midpoint"
    assert not s["orbit_allowed"] and len(path) == 2
    assert path[0][1] is y and all(np.array_equal(a, b) for a, b in zip(y, start))
    root = dense(path[-1][1])
    assert (
        abs(np.linalg.norm(root) - 1) < 1.0e-10 and np.linalg.norm(root - root.conj().T) < 1.0e-10
    )
    assert np.linalg.norm(root - expected) < 1.0e-4 and np.linalg.norm(root + expected) > 1.999
    assert s["indicators"]["branch_overlap"] > 0
    assert len(s["attempts"]) <= 2
    if p == [0.1, 0.7, 0.2, 0]:
        # The large supporting subspace masks a new orthogonal direction.
        assert s["attempts"] and s["seed"] != s["predictor"]["beta"] / np.sqrt(q)


def test_seed_limits_and_projected_search():
    for p, order in [([1, 0, 0, 0], 0.5), ([0.2, 0.4, 0.3, 0.1], 1.0)]:
        _, y = setup(p)
        a, b = [prediction(y, OPS, q, "overlap")[1]["beta"] for q in (1.0e-9, 1.0e-7)]
        assert abs(np.log(b / a) / np.log(100) - order) < 1.0e-5
        _, r = prediction(y, OPS, 0.003, "projected")
        assert r["projected"] <= r["projected_base"] + 1e-15


def test_gauge_rotation_and_complex_ops():
    rho, y = setup([0.2, 0.4, 0.3, 0.1])
    ops = {0: (Y + X) / np.sqrt(2), 1: X}
    alt = [a.copy() for a in y]
    n = alt[0].shape[-1]
    gauge = np.diag(np.linspace(0.3, 2.0, n) * np.exp(1j * np.arange(n)))
    alt[0] = alt[0] @ gauge
    alt[1] = np.tensordot(np.linalg.inv(gauge), alt[1], axes=(1, 0))
    assert np.linalg.norm(dense(y) - dense(alt)) < 1.0e-11
    q = 0.003
    u = np.kron(np.kron(ops[0], X), np.eye(4))
    expected = square((1 - q) * rho + q * u @ rho @ u.conj().T)
    c = Controller(25)
    for inp in (y, alt):
        c.rotated()
        path, s = c.expose(inp, ops, exposure(q)[0])
        assert s["status"] == "complete"
        assert np.linalg.norm(dense(path[-1][1]) - expected) < 1.0e-4


def test_quiet_and_timeout_rollback():
    _, y = setup([0.1, 0.2, 0.3, 0.4])
    old = [a.copy() for a in y]
    c = Controller(25)
    path, s = c.expose(y, OPS, 0.0)
    assert path[-1][1] is y and s["backend"] == "identity"
    path, s = c.expose(y, OPS, exposure(1.0e-12)[0])
    assert np.linalg.norm(dense(path[-1][1]) - dense(y)) < 1.0e-9
    path, s = c.expose(y, OPS, exposure(0.001)[0], seconds=0.0)
    assert len(path) == 1 and path[0][1] is y and s["status"] == "budget"
    assert all(np.array_equal(a, b) for a, b in zip(old, y))


def test_bad_branch_and_rejected_retry(monkeypatch):
    _, y = setup([0.1, 0.7, 0.2, 0])
    z = [a.copy() for a in y]
    real = solver.expose
    history = []

    def wrong(*args, **kw):
        history.append(args[0])
        path, r = real(*args, **kw)
        negative = list(path[-1][1])
        negative[0] = -negative[0]
        path[-1] = (path[-1][0], negative)
        return path, r

    monkeypatch.setattr(solver, "expose", wrong)
    path, s = Controller(25).expose(y, OPS, exposure(0.002)[0])
    assert s["status"] == "unsafe numerical endpoint" and len(path) == 1 and path[0][1] is y
    assert len(history) == 2 and all(before is y for before in history)
    assert all(np.array_equal(a, b) for a, b in zip(z, y))


def test_unchanged_large_exposure():
    _, y = setup([0.1, 0.2, 0.3, 0.4])
    p, s = Controller(25).expose(y, OPS, 20.0)
    r, t = solver.expose(y, OPS, 20.0, policy=solver.Policy(orbit=False))
    assert s["status"] == t["status"] == "complete" and s["small_exposure"] is False
    assert all(np.array_equal(a, b) for a, b in zip(p[-1][1], r[-1][1]))
