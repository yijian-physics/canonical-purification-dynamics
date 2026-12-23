"""Implementation-independent gate, trajectory and information checks."""

import numpy as np
import pytest

from .distant_pair import optimum
from .lift import Dense, clock, rotations, step
from .plain_mps import MPS
from .reference import initial, populations
from .sampler import advance_population, initial_population
from .study import one_clock


@pytest.mark.parametrize("method", ["plane", "polar"])
@pytest.mark.parametrize("alpha", [0, 0.44, 1])
def test_whole_triple_even_with_empty_words(method, alpha):
    p = np.random.default_rng(7).random((4, 8, 2))
    p[0, :, 1] = 0
    p[1, 1:, :] = 0
    p[2, ::2, :] = 0
    k = clock(alpha, 0.125)
    u = rotations(p.ravel(), k, 2, 1, method)
    for a in range(4):
        for b in range(2):
            gate, column = u[2*a+b], p[a, :, b]
            np.testing.assert_allclose(gate.T @ gate, np.eye(8), atol=2e-14)
            np.testing.assert_allclose(gate @ np.sqrt(column), np.sqrt(k @ column),
                                       atol=1e-14, rtol=0)
    np.testing.assert_array_equal(u[1], np.eye(8))


@pytest.mark.parametrize("method", ["plane", "polar"])
@pytest.mark.parametrize("density", [0.5, "edges", "seeded", "dimer"])
def test_cross_seam_signed_feedback(method, density):
    x = Dense(8, density)
    mps = MPS(8, density, 16)
    for offset in (0, 5):
        for state in (x, mps):
            step(state, 0.44, 0.125, 2, 1, method, offset)
        np.testing.assert_allclose(mps.dense(), x.x, atol=2e-12, rtol=0)


@pytest.mark.parametrize("method", ["plane", "polar"])
def test_full_ring_is_physical_split_and_refines(method):
    exact = np.sqrt(next(populations(6, 0.44, [1.0], "seeded")))
    errors = []
    for intervals in (4, 8, 16):
        x = Dense(6, "seeded")
        p = initial_population(6, "seeded", 16)
        for _ in range(intervals):
            step(x, 0.44, 1/intervals, 2, 1, method)
            advance_population(p, 0.44, 1/intervals)
        reference = p.dense()
        # Compare squared amplitudes on the whole space, including exact zeros.
        np.testing.assert_allclose(x.x**2, reference / reference.sum(), atol=3e-14)
        assert x.x.min() > -2e-14
        errors.append(np.linalg.norm(x.x - exact))
    assert np.all(np.asarray(errors[1:]) < 0.3 * np.asarray(errors[:-1]))


@pytest.mark.parametrize("prep, b", [("edges", 0.5), ("seeded", -1)])
def test_identical_proper_marginals_different_one_clock_costs(prep, b):
    n = 10
    p = initial(n, prep)
    for site in range(n):
        np.testing.assert_array_equal(p.reshape((2,)*n).sum(axis=site), 2.0**(1-n))
    for r in range(4):
        data = one_clock(p, n, 0, r, 0.44)
        assert data["triple_cmi"] > 0.13
        assert abs(data["loss"]) < 1e-14
        assert data["plane"] > 0.008
        assert data["polar"] < 2e-14
        assert data["best_frozen_buffer"] < 2e-14
    for q, fair in zip(populations(n, 0.44, [0, 1, 8], prep),
                       populations(n, 0.44, [0, 1, 8])):
        norm2 = np.linalg.norm(np.sqrt(q) - np.sqrt(fair)) ** 2
        assert norm2 == pytest.approx(2 - np.sqrt(1+b) - np.sqrt(1-b), abs=1e-14)


@pytest.mark.parametrize("alpha", [0.05, 0.44, 0.8])
def test_far_site_obstruction(alpha):
    p = initial(10, "pair")
    assert p.min() > 0
    bound = optimum(alpha, 0.125)
    assert bound > 0.06
    for r in range(4):
        data = one_clock(p, 10, 0, r, alpha)
        assert data["loss"] > 0.08
        assert data["best_frozen_buffer"] == pytest.approx(bound, abs=2e-14)
        assert min(data["plane"], data["polar"]) >= bound - 1e-14


def test_one_clock_information_bounds():
    rng = np.random.default_rng(9)
    for j in range(9):
        p = rng.random(512) ** 3
        p /= p.sum()
        data = one_clock(p, 9, j, j % 3, 0.44)
        assert 0 <= data["loss"] <= data["triple_cmi"]
        assert data["plane"]**2 <= 4 * data["triple_cmi"]
        assert data["polar"]**2 <= 2 * data["loss"]
        assert data["best_frozen_buffer"] <= min(data["plane"], data["polar"]) + 1e-14
