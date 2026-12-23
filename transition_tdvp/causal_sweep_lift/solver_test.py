"""Numerical controls at the gate and causal-state boundary."""

from copy import deepcopy
import numpy as np
import pytest
from .solver import Lift, Composed, old, norm, adj
from .moments import moment, extend, combine
from .cold import Context
from ..predictor_drift_lift.mesh import m
from ..adaptive_support_bond_lift.solver_test import unitary
from factor_tdvp.tangent_solver import matrix_to_mpo


def random_state(n=5):
    rng = np.random.default_rng(16)
    a = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
    t = a @ adj(a)
    t /= norm(t)
    return matrix_to_mpo(t, n)


def gate(j):
    return m.lift.Op("mix", j, 2, 0.004)


def moment_full(f):
    return np.einsum("ars,irt,jst->aij", f.conj(), f, f.conj()).reshape(len(f), -1)


def test_cached_products():
    rng = np.random.default_rng(192)
    f = unitary(rng, 4)[:, :3].T.reshape(3, 2, 2)
    g = unitary(rng, 4)[:, :2].T.reshape(2, 2, 2)
    both = np.stack([np.kron(u, v) for u in f for v in g])
    assert norm(combine(moment(f), moment(g)) - moment_full(both)) < 1.0e-12
    core = unitary(rng, 12)[:, :4].reshape(3, 4, 4)
    occ = np.stack(
        [sum(np.kron(u, c[:, j].reshape(2, 2)) for u, c in zip(f, core)) for j in range(4)]
    )
    assert norm(extend(moment(f), core) - moment_full(occ)) < 1.0e-12


def test_cold():
    y = random_state()
    a = Context(5, y=y)
    b = Lift(5, y=y)
    for z in (a, b):
        z.step(gate(1))
    assert norm(m.matrix(a.y.tensors) - m.matrix(b.y.tensors)) < 1e-12
    assert not b.edges


def warm():
    z = Lift(5, y=random_state())
    for j in [0, 1, 2, 3]:
        z.step(gate(j))
    return z


def test_coherent():
    z = warm()
    inp = m.matrix(z.y.tensors)
    l, w, g, _ = z.step(m.lift.Op("xx", 0, 2, 0.1))
    assert isinstance(g, Composed)
    y = m.unfold(inp, 5, l, w)
    out = g.act(y[None])[0]
    np.testing.assert_allclose(out, m.unfold(m.matrix(z.y.tensors), 5, l, w), atol=2e-9)
    h = g.act(np.eye(4**w)[None])[0]
    assert norm(adj(h) @ h - np.eye(4**w)) < 1e-9
    assert z.history[-1]["remaining"] <= z.history[-1]["request"] + 1e-10


def test_small_unitary():
    z = warm()
    before = deepcopy(z.history)
    z.coherent(0, 2, unitary(np.random.default_rng(49), 4))
    assert before == z.history[:-1] and z.history[-1]["composed"]


@pytest.mark.parametrize("cut", [1, 4])
def test_gauge(cut):
    a = warm()
    b = a.duplicate()
    U = unitary(np.random.default_rng(cut), 4)
    b.regauge(cut, U)
    assert norm(m.matrix(a.y.tensors) - m.matrix(b.y.tensors)) < 1e-12
    for obj in (a, b):
        obj.step(gate(2))
    assert norm(m.matrix(a.y.tensors) - m.matrix(b.y.tensors)) < 1e-7


def test_complex_kraus():
    a = warm()
    b = a.duplicate()
    rng = np.random.default_rng(416)
    K = unitary(rng, 12)[:, :4].reshape(3, 4, 4)
    U = unitary(rng, 3)
    a.channel(2, 2, K)
    b.channel(2, 2, np.einsum("uv,vij->uij", U, K))
    assert norm(m.matrix(a.y.tensors) - m.matrix(b.y.tensors)) < 1e-7


def test_chart_crossing():
    a = warm()
    assert a.mem[-1][2][0] == 1
    a.step(gate(0))
    assert a.history[-1]["feedback"]["prior"] == 0


def test_cap():
    a = warm()
    a.horizon = 1
    a.step(gate(3))
    assert a.history[-1]["feedback"]["age"] == 0
    a.step(gate(3))
    assert a.history[-1]["feedback"]["age"] == 1
    a.step(gate(3))
    assert a.history[-1]["feedback"]["age"] == 0


@pytest.mark.parametrize("op", [gate(2), m.lift.Op("xx", 0, 2, 0.02)])
def test_rollback(op, monkeypatch):
    a = warm()
    b = a.duplicate()
    raw = a._emit

    def stop(*args):
        raw(*args)
        raise ArithmeticError("after emission")

    monkeypatch.setattr(a, "_emit", stop)
    with pytest.raises(ArithmeticError):
        a.step(op)
    assert a.history == b.history and a.y.center == b.y.center and a.bill() == b.bill()
    assert a.failed[-1]["seconds"] > 0
    for u, v in zip(a.y.tensors, b.y.tensors):
        assert np.array_equal(u, v)
    assert np.array_equal(a.mem[-1][2][1], b.mem[-1][2][1])
    assert a.edges.keys() == b.edges.keys()
    for k in a.edges:
        assert np.array_equal(a.edges[k][2], b.edges[k][2])


def test_public_interface():
    from . import make_lift

    rng = np.random.default_rng(97)
    u = unitary(rng, 4)
    K = unitary(rng, 12)[:, :4].reshape(3, 4, 4)
    y = random_state()
    model = make_lift(5, y)
    check = Lift(5, y=y)
    for s in (model, check):
        s.channel(1, 2, K)
        s.coherent(2, 2, u)
        s.channel(2, 2, K)
    np.testing.assert_allclose(
        m.matrix(model.y.tensors), m.matrix(check.y.tensors), atol=1.0e-11, rtol=0
    )
    assert model.history[-1]["sweep"]
    with pytest.raises(TypeError):
        make_lift(5, arm="baseline")
