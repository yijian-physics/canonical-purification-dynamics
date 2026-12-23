"""Direct physical checks, including scaling, internal exposures and signed certificates."""

import numpy as np
import pytest

from factor_tdvp.tangent_solver import matrix_to_mpo
from .driver import ref, model, observe, protocol
from . import tune, witness, verify17
from ..physical import direct, pauli
from ...dynamical_markov.reference import root
from ...compact_siip import site
from ...projected import _COORDS as C


def dense(y):
    t = y[0]
    for b in y[1:]:
        t = (t.reshape(-1, len(b)) @ b.reshape(len(b), -1)).reshape(1, -1, b.shape[-1])
    return pauli.physical(t, len(y))


def test_single_center():
    n = 5
    rng = np.random.default_rng(233)
    Q = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]
    g = Q @ np.diag([1.0, -1.0]) @ Q.conj().T
    a = Q @ np.diag([0.59, 0.41]) @ Q.conj().T
    y = [root(a).reshape(1, 4, 1) for _ in range(n)]
    path, info = tune.expose(y, {2: model.X}, 0.015, policy=tune.policy())
    assert info["backend"] == "center"
    p = -0.5 * np.expm1(-0.03)
    expected = list(y)
    expected[2] = root((1 - p) * a + p * model.X @ a @ model.X).reshape(1, 4, 1)
    assert ref.chain_distance(path[-1][1], expected) < 3e-6
    assert tune.center_solve(y, {0: g, 1: g}, 0.01, tune.policy()) is None
    assert tune.center_solve(y, {0: g}, 0.1, tune.policy()) is None
    assert tune.center_solve(y, {0: Q}, 0.01, tune.policy()) is None


@pytest.mark.parametrize("theta", [0, 0.17])
def test_gauge(theta):
    z = np.diag(np.exp(-0.5j * theta * np.array([1, -1])))
    g = z @ model.X @ z.conj().T
    y = [np.array([0.8, 0.0, 0.0, 0.6]).reshape(1, 4, 1)] * 5
    path, _ = tune.expose(y, {0: g}, 0.02, policy=tune.policy())
    old = ref.matrix(y)
    u = np.kron(g, np.eye(16))
    p = -0.5 * np.expm1(-0.04)
    expected = root((1 - p) * old @ old + p * u @ old @ old @ u)
    assert np.linalg.norm(expected - ref.matrix(path[-1][1])) < 4e-6


@pytest.mark.parametrize("n,v", [(5, 0.5), (7, 0.5), (7, 1.4)])
def test_taylor(n, v):
    a = pauli.Train(n).A
    r = dense(a)
    rails, norm = witness.rails(n, v)
    error = 0.0
    for h in [0.001, 0.009, 0.02375, 0.025]:
        a, e, _ = witness.segment(a, h, rails, norm, 1e-9, 32)
        error += e
        r = direct.segment(r, v, h)
        assert np.linalg.norm(dense(a) - r) * 2 ** (0.5 * n) <= error + 1.0e-11
        ops = direct.schedule(n, v, h, True)[-2 * n :]
        for p, op in zip(witness.refresh(a, h), ops):
            r = direct.apply(r, op)
        assert np.linalg.norm(dense(a) - r) * 2 ** (0.5 * n) <= error + 1.0e-11


def test_weighted_gap():
    n = 7
    a = pauli.Train(n).A
    h = 0.025
    x = direct.segment(dense(a), 0.5, h)
    rails, norm = witness.rails(n, 0.5)
    a, e, _ = witness.segment(a, h, rails, norm, 1e-9, 32)
    y = [np.sqrt([0.7, 0.0, 0.0, 0.3]).reshape(1, 4, 1) for _ in range(n)]
    siteops = [(1.0, {k: model.X, k + 1: model.X}) for k in range(n - 1)]
    q = [(C.conj() @ v).real for v in y]
    site.rotate(q, 0.72 * h, siteops, 32, 1e-12)
    z = site.physical(q)
    actual = np.linalg.norm(ref.matrix(z) - root(x))
    assert actual > 1.0e-5
    check = verify17.measure(a, z, e)
    assert actual <= check["upper"] < 0.1
    assert np.linalg.norm(dense(witness.square(z)) - ref.matrix(z) @ ref.matrix(z)) < 1.0e-11
    neg = list(z)
    neg[0] = -neg[0]
    assert verify17.measure(a, neg, e)["gap"] >= 1.0


def test_half():
    s, d = protocol.exposure(model.TC, 20.0)
    assert not d and -0.5 * np.expm1(-2 * s) == 0.5
    for t in model.TIMES:
        s, d = protocol.exposure(t, 20.0)
        p = -0.5 * np.expm1(-2 * s)
        assert abs((1 - p if d else p) + np.expm1(-t)) < 1.0e-15
