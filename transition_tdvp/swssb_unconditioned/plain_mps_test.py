"""Dense controls on a ring with general real rotations and linear channels."""

import numpy as np
import pytest

from .plain_mps import MPS


def _axes(n, first, width):
    sites = [(first + j) % n for j in range(width)]
    return sites + [j for j in range(n) if j not in sites]


def _marginal(x, n, first, width):
    perm = _axes(n, first, width)
    y = x.reshape((2,) * n).transpose(perm).reshape(1 << width, -1)
    return y.sum(axis=1) / y.sum()


def _apply(x, n, center, l, r, turns):
    perm = _axes(n, center - l - 1, l + 3 + r)
    y = x.reshape((2,) * n).transpose(perm).copy()
    y = y.reshape(1 << l, 8, 1 << r, -1)
    for i in range(1 << l):
        for j in range(1 << r):
            y[i, :, j] = turns[(i << r) + j] @ y[i, :, j]
    y = y.reshape((2,) * n).transpose(np.argsort(perm)).ravel()
    return y / np.linalg.norm(y)


@pytest.mark.parametrize("n, density, l, r", [(7, 0.31, 1, 0), (8, "dimer", 1, 2), (6, 0.5, 1, 2)])
def test_periodic_rotations(n, density, l, r):
    rng = np.random.default_rng(122)
    state = MPS(n, density, 32)
    v = np.sqrt([0.5, 0, 0, 0.5]) if density == "dimer" else np.sqrt([1 - density, density])
    x = np.ones(1)
    while x.size < 1 << n:
        x = np.kron(x, v)
    initial = MPS(n, density, 32)
    np.testing.assert_allclose(state.dense(), x)
    for center in (*range(n), *reversed(range(n))):
        turns = np.linalg.qr(rng.normal(size=(1 << (l + r), 8, 8)))[0]
        seen = []
        state.apply(center, l, r, lambda p: seen.append(p) or turns)
        exact_p = _marginal(x**2, n, center - l - 1, l + 3 + r)
        np.testing.assert_allclose(seen[0], exact_p, atol=2e-14)
        x = _apply(x, n, center, l, r, turns)
        np.testing.assert_allclose(state.dense(), x, atol=3e-14)
        assert state.norm() == pytest.approx(1.0)
        for j in (center, state.cut - 1, state.cut):
            np.testing.assert_allclose(state.marginal(j, 3), _marginal(x**2, n, j, 3), atol=5e-14)
        assert state.overlap(initial) == pytest.approx(x @ initial.dense(), abs=5e-14)
        assert initial.overlap(state) == pytest.approx(x @ initial.dense(), abs=5e-14)
        assert state.overlap(state) == pytest.approx(1.0)
    assert state.swaps > 0


def test_shared_population_gate():
    n = 8
    state = MPS(n, 0.4, 32)
    x = state.dense()
    rng = np.random.default_rng(8)
    for j in range(n):
        k = rng.uniform(size=(8, 8))
        k /= k.sum(axis=0)
        state.apply(j, 0, 0, lambda p: k)
        x = _apply(x, n, j, 0, 0, [k])
        for start in (0, 2, j, state.cut - 1):
            p = state.to_population_marginal(start, 4)
            np.testing.assert_allclose(p, _marginal(x, n, start, 4), atol=2e-14)


def test_capped_swaps_and_errors():
    rng = np.random.default_rng(10)
    state = MPS(14, cap=3)
    for j in range(14):
        k = np.linalg.qr(rng.normal(size=(8, 8)))[0]
        state.apply(j, 1, 1, lambda p: k)
        assert state.norm() == pytest.approx(1.0)
        assert state.bond_dimension() <= 3
    assert state.gate_cut > 0 and state.seam_cut > 0
    with pytest.raises(ValueError):
        state.apply(0, 6, 6, lambda p: k)
    with pytest.raises(ValueError):
        MPS(5, "dimer")
    with pytest.raises(ValueError):
        MPS(4, cap=0)
    with pytest.raises(ValueError):
        state.apply(0, 0, 0, lambda p: np.zeros((4, 4)))
