"""Finite enumeration controls for the independent population observer."""

import numpy as np
import pytest

from .lift import clock, step
from .plain_mps import MPS
from .reference import initial
from .sampler import _Law, advance_population, initial_population, score


def _words(n):
    return np.asarray(list(np.ndindex((2,) * n)), dtype=bool)


@pytest.mark.parametrize("density", [0.32, "dimer"])
def test_plain_population_evolution(density):
    n = 8
    population = initial_population(n, density, 32)
    p = MPS(n, density, 32).dense() ** 2
    np.testing.assert_allclose(population.to_population_marginal(0, n), p, atol=1e-15)
    for dt in (0.125, 0.25):
        advance_population(population, 0.22, dt)
        k = clock(0.22, dt / 2)
        for center in (*range(n), *reversed(range(n))):
            axes = np.roll(np.arange(n), 1 - center)
            view = p.reshape((2,) * n).transpose(axes).reshape(8, -1)
            p = (k @ view).reshape((2,) * n).transpose(np.argsort(axes)).ravel()
        approx = population.dense()
        np.testing.assert_allclose(approx / approx.sum(), p, atol=1e-14)


def test_all_likelihoods_and_signs_for_different_cuts():
    n = 8
    x, pop = MPS(n, 0.37, cap=32), initial_population(n, 0.37, cap=32)
    turns = np.linalg.qr(np.random.default_rng(56).normal(size=(8, 8)))[0]
    x.apply(0, 1, 2, lambda p: turns)
    advance_population(pop, 0.7, 0.125)
    assert pop.cut != x.cut
    for state, linear in ((x, False), (pop, True)):
        logp, sign, clipped, dead = _Law(state, linear).paths(_words(n))
        expected = state.dense()
        if not linear:
            assert np.any(sign < 0)
            np.testing.assert_array_equal(sign, np.sign(expected))
            expected = expected**2
        np.testing.assert_allclose(np.exp(logp), expected / expected.sum(), atol=2e-15)
        assert clipped == dead == 0


def test_signed_mixture_matches_dense_without_modifying_either_train():
    n = 10
    x, pop = MPS(n, cap=32), initial_population(n, cap=32)
    step(x, 0.15, 0.25, 1, 1)
    for _ in range(2):
        advance_population(pop, 0.15, 0.125)
    actual, reference = x.dense(), pop.dense()
    expected = np.linalg.norm(actual - np.sqrt(reference / reference.sum()))
    data = score(x, pop, samples=32768, seed=241)
    assert abs(expected**2 - data["squared_estimate"]) < 5 * data["squared_se"]
    assert data["clipped"] == data["zero_prefixes"] == 0
    assert data == score(x, pop, samples=32768, seed=241)
    np.testing.assert_array_equal(actual, x.dense())
    np.testing.assert_array_equal(reference, pop.dense())
    assert score(pop, pop, x_is_population=True, samples=16)["estimate"] == 0


def test_extreme_sign_and_disjoint_support():
    x, pop = MPS(8), initial_population(8)
    x.tensors[0] *= -1
    assert score(x, pop, samples=128)["estimate"] == pytest.approx(2.0)
    x, pop = MPS(8, 0.0), initial_population(8, 1.0)
    d = score(x, pop, samples=128)
    assert d["estimate"] == pytest.approx(np.sqrt(2))
    assert d["zero_prefixes"] > 0
    with pytest.raises(ValueError):
        score(x, pop, samples=3)


@pytest.mark.parametrize("n", [3, 4, 7, 12])
@pytest.mark.parametrize("density", ["filled", "edges", "fair_edges", "seeded"])
def test_preparations_without_labels(n, density):
    expected = initial(n, density)
    x = MPS(n, density, 2)
    p = initial_population(n, density, 2)
    assert x.gates == p.gates == x.cut == p.cut == 0
    np.testing.assert_allclose(x.dense(), np.sqrt(expected), atol=3e-14, rtol=0)
    np.testing.assert_allclose(p.dense() / p.dense().sum(), expected, atol=3e-14, rtol=0)
