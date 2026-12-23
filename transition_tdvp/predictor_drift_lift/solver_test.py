"""Check what is observable, what is committed and what may be carried."""

import ast, inspect
import numpy as np
import pytest
from . import solver, response
from .solver import Lift, Adaptive, base, old, insertion, norm, adj
from .response import matrices, paired, estimate
from ..adaptive_support_bond_lift.solver_test import unitary, m, op


@pytest.mark.parametrize("deficient", [True, False])
def test_product_and_supported_equation(deficient):
    rng = np.random.default_rng(8356)
    U = unitary(rng, 4)
    a = U @ np.diag([0.7, 0.3, 0, 0] if deficient else [0.5, 0.3, 0.15, 0.05]) @ adj(U)
    K = unitary(rng, 12)[:, :4].reshape(3, 4, 4)
    Q = unitary(rng, 3)
    x0 = m.ref.root(a)
    x = paired(x0[None], np.empty((1, 16, 1)), 2)
    target = m.ref.root(sum(k @ a @ adj(k) for k in K))
    for g in [K, np.einsum("ij,jkl->ikl", Q, K)]:
        for fn in [response.response, estimate]:
            y, info = fn(x, 2, g)
            assert norm(matrices(y, 2)[0] - target) < 5e-8
            assert info["regularization"] < 1e-10
    identity, info = estimate(x, 2, [np.eye(4)])
    assert norm(identity - x) < 5e-8 and info["near_null"] < 1e-7


def test_response_is_linear_at_fixed_marginal_and_hermitian():
    rng = np.random.default_rng(7241)
    d = 8
    A = rng.normal(size=(4, d, d)) + 1j * rng.normal(size=(4, d, d))
    A += adj(A)
    A /= norm(A)
    x = paired(A, np.empty((2, 64, 2)), 3)
    K = unitary(rng, 3 * d)[:, :d].reshape(3, d, d)
    T, _ = response.response(x, 3, K)
    Y = matrices(T, 3)
    assert norm(adj(Y) - Y) < 1e-11
    C = (A @ adj(A)).sum(0)
    M = m.ref.root(C)
    R = m.ref.root(sum(k @ C @ adj(k) for k in K))
    assert norm(Y @ R + R @ Y - sum(k @ (M @ A + A @ M) @ adj(k) for k in K)) < 1e-10
    U = unitary(rng, 2)
    V = unitary(rng, 2)

    def rotate(b):
        return ((U @ b.reshape(2, -1)).reshape(b.shape)) @ V

    out = estimate(rotate(x), 3, K)[0]
    assert norm(out - rotate(estimate(x, 3, K)[0])) < 1e-10


def test_generic_complex_kraus_closure():
    rng = np.random.default_rng(4153)
    ks = unitary(rng, 12)[:, :4].reshape(3, 4, 4)
    kt = np.einsum("ij,jkl->ikl", unitary(rng, 3), ks)
    a = Lift(5)
    a.coherent(0, 2, unitary(rng, 4))
    for j in [0, 3, 1]:
        b = a.duplicate()
        a.channel(j, 2, ks)
        b.channel(j, 2, kt)
        assert norm(m.matrix(a.y) - m.matrix(b.y)) < 1e-6
        assert a.history[-1]["defect"] < 1e-8
    with pytest.raises(ValueError):
        a.channel(3, 2, ks * 0.5)
    assert len(a.history) == 4


def entangled(arm="joint"):
    y = m.ref.root(m.ref.bath_layer(m.ref.rho(7, 1.2, 0.8), 0.0))
    return Lift(7, arm=arm, y=m.matrix_to_mpo(y, 7), geometry="66")


def test_internal_transport_gauge_and_compression():
    a = entangled()
    a.step(op(2))
    b = a.duplicate()
    cut, F = b.mem[-1][2]
    assert cut == 6
    b.regauge(cut, unitary(np.random.default_rng(1), len(F)))
    assert norm(m.matrix(a.y) - m.matrix(b.y)) < 1e-10
    assert norm(a.mem[-1][2][1] - b.mem[-1][2][1]) > 1e-7
    for obj in (a, b):
        obj.step(op(3))
        r, s = [h["feedback"] for h in obj.history]
        assert s["internal"] and s["accepted"] and s["age"] == 1
        assert abs(s["prior"] - r["saved"]) < 1e-9
        assert 0 < s["saved"] <= 0.0050001 and s["bytes"] <= 16 * 4**6
        assert abs(s["change"]) <= 0.00201
    assert norm(m.matrix(a.y) - m.matrix(b.y)) < 2e-6


def test_backwards_sweep():
    a = entangled()
    a.step(op(4))
    cut, F = a.mem[-1][2]
    assert cut == 1
    y = a.y
    assert abs(norm(insertion(y, 1, 6, cut, F)) - a.history[0]["feedback"]["saved"]) < 1e-10
    a.step(op(2))
    assert a.history[1]["feedback"]["internal"]


@pytest.mark.parametrize("arm", ["baseline", "predict", "drift", "joint", "instant", "none"])
def test_history_resets(arm):
    a = Lift(9, arm=arm, geometry="44")
    a.step(op(0))
    a.step(op(7))
    log = a.history[-1]["feedback"]
    assert log["age"] == 0 and not log["accepted"]
    for _ in range(4):
        a.step(op(7))
    if arm != "none":
        assert [q["feedback"]["age"] for q in a.history[-4:]] == [1, 2, 3, 0]
    a.coherent(0, 2, np.eye(4))
    a.step(op(7))
    assert a.history[-1]["feedback"]["age"] == 0
    assert len(a.history) == a.bill()["gates"] == 8


def test_commit_rejected_after_partial_work(monkeypatch):
    a = entangled()
    a.step(op(2))
    b = a.duplicate()

    def injected(*args):
        raise ArithmeticError("atomic")

    monkeypatch.setattr(a, "retain", injected)
    with pytest.raises(ArithmeticError):
        a.step(op(3))
    assert not hasattr(a, "_map") and not hasattr(a, "_residue")
    assert a.history == b.history and a.clock == b.clock and np.array_equal(a.height, b.height)
    assert a.y.center == b.y.center and all(
        np.array_equal(x, y) for x, y in zip(a.y.tensors, b.y.tensors)
    )
    assert np.array_equal(a.mem[-1][2][1], b.mem[-1][2][1])
    assert a.failed[-1]["seconds"] > 0 and len(a.failed[-1]["trials"]) == 1
    a.workspace_bytes = 1
    with pytest.raises(MemoryError):
        a.step(op(2))
    assert a.failed[-1]["trials"][0]["reason"] == "workspace" and a.history == b.history


def test_reject_bad_feedback(monkeypatch):
    a = entangled()
    a.step(op(2))
    comp = base.compact

    def wrapper(X, T):
        g = comp(X, T)
        if norm(T - X) < 0.0021:
            g.rotation = -np.eye(len(g.rotation))
        return g

    monkeypatch.setattr(base, "compact", wrapper)
    a.step(op(3))
    assert a.history[-1]["feedback"]["reason"] == "rollback" and a.bill()["feedback_accept"] == 0
    assert len(a.history) == 2


def test_base_reproduces_and_cold_factorial():
    a = Adaptive(7)
    b = Lift(7, "baseline")
    for j in (0, 1, 2, 3, 4, 5):
        for c in [a, b]:
            c.step(op(j, 0.004))
        assert norm(m.matrix(a.y) - m.matrix(b.y)) < 1e-7
    for names in [("baseline", "drift"), ("predict", "joint")]:
        x, y = map(entangled, names)
        x.step(op(2))
        y.step(op(2))
        assert norm(m.matrix(x.y) - m.matrix(y.y)) < 1e-8


def test_static_boundary():
    assert list(inspect.signature(Lift.channel).parameters) == ["self", "j", "d", "K"]
    for source in [solver, response]:
        for node in ast.walk(ast.parse(inspect.getsource(source))):
            if isinstance(node, ast.ImportFrom):
                assert node.module in {
                    "adaptive_support_bond_lift.solver",
                    "context_corrected_lift.predict",
                    "response",
                    "time",
                }
            if isinstance(node, ast.Import):
                assert all(x.name == "numpy" for x in node.names)
            if isinstance(node, ast.Attribute):
                assert node.attr not in {
                    "root",
                    "reference",
                    "expose",
                    "evolve",
                    "exact",
                    "optimum",
                    "loss",
                    "load",
                    "read",
                    "read_text",
                    "to_matrix",
                    "seed",
                    "random",
                    "dense",
                    "circuits",
                }
