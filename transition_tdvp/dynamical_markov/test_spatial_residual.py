"""Check ambient residuals with independent dense and product-state examples."""

import numpy as np
import pytest

from .model import X, Z, spin, terms
from .spatial_residual import relative_residual


def _dense(cores):
    pauli = (np.eye(2), X, np.array([[0, -1j], [1j, 0]]), Z)
    operators = [np.ones((1, 1))]
    for core in cores:
        operators = [
            sum(
                core[i, k, j] * np.kron(op, p) / np.sqrt(2.0)
                for i, op in enumerate(operators)
                for k, p in enumerate(pauli)
            )
            for j in range(core.shape[-1])
        ]
    return operators[0]


def test_ambient_residual_dense():
    n = 5
    rng = np.random.default_rng(739)
    ranks = [1, 2, 3, 2, 4, 1]
    y = [rng.normal(size=(l, 4, r)) for l, r in zip(ranks, ranks[1:])]
    vs = {i: rng.normal(size=y[i].shape) for i in (0, 2, 4)}
    H, L = terms(n, 0.5)
    H.append((0.36, {1: np.array([[0, -1j], [1j, 0]])}))
    L.append((0.67, {0: np.diag([1, 1j]), 3: X}))
    root = _dense(y)
    v = sum(_dense(y[:i] + [a] + y[i + 1 :]) for i, a in vs.items())
    rho = root @ root
    h = sum(c * spin(n, op).toarray() for c, op in H)
    rhs = -1j * (h @ rho - rho @ h)
    for g, op in L:
        jump = spin(n, op).toarray()
        rhs += g * (jump @ rho @ jump.conj().T - rho)
    expected = np.linalg.norm(root @ v + v @ root - rhs) / np.linalg.norm(rhs)
    assert abs(relative_residual(y, vs, H, L) - expected) < 1.0e-13
    assert relative_residual(y, {}, H, L) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        relative_residual(y, vs, H, [(1.0, {1: np.diag([1.0, 0.0])})])


@pytest.mark.parametrize("n", [17, 33, 65])
def test_small_relative_residual(n):
    zero = np.array([1.0, 0.0, 0.0, 1.0]).reshape(1, 4, 1) / np.sqrt(2)
    tangent = np.array([0.0, 0.0, -np.sqrt(2), 0.0]).reshape(1, 4, 1)
    y = [zero] * n
    H = [(1.0, {i: X}) for i in range(n)]
    for delta in (0.0, 1.0e-11):
        vs = {i: (1 + delta) * tangent for i in range(n)}
        assert abs(relative_residual(y, vs, H, []) - delta) < 2.0e-14
