"""Independent checks on physical observers and the jump-generated subspace."""

import numpy as np
import pytest

from factor_tdvp.tangent_solver import matrix_to_mpo

from ..compact_siip.orbit import _triple, orbit
from ..dynamical_markov.model import TC, X, Z
from ..dynamical_markov.reference import rho, root
from .bridge import _target
from .crossing_reference import chain_distance, matrix, physical_prefix, score, strang


@pytest.mark.parametrize("n", [5, 7])
def test_bath_prefix_physical(n):
    for t in (0.001, TC - 0.001, TC, TC + 0.001, 1.2):
        a = rho(n, 0.5, t)
        for k in range(n // 2):
            ix = np.arange(len(a)) ^ (5 << (n - 2 * k - 3))
            b = a[np.ix_(ix, ix)]
            for u in (0.0, 0.11, 9.0):
                p = -0.5 * np.expm1(-2 * u)
                assert (
                    np.linalg.norm(root(a * (1 - p) + b * p) - physical_prefix(n, 0.5, t, k, u))
                    < 1.0e-7
                )
                assert (
                    np.linalg.norm(
                        root(a * p + b * (1 - p)) - physical_prefix(n, 0.5, t, k, u, True)
                    )
                    < 1.0e-7
                )
            a = np.exp(-t) * a - np.expm1(-t) * b
            assert np.linalg.norm(root(a) - physical_prefix(n, 0.5, t, k, finish=True)) < 1.0e-7
        assert np.linalg.norm(root(a) - root(rho(n, 0.5, t, True))) < 1.0e-7


def test_cubic_physical_contraction():
    rng = np.random.default_rng(680)
    A = [rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16)) for _ in range(3)]
    m = [matrix_to_mpo(x, 4).tensors for x in A]
    assert abs(_triple(*m) - np.trace(A[0] @ A[1] @ A[2])) < 1.0e-10


@pytest.mark.parametrize("n", [5, 7])
def test_joined_full_mpo(n):
    y = matrix_to_mpo(root(rho(n, 0.5, TC, True)), n).tensors
    assert chain_distance(y + y, _target(y, 0)) < 1.0e-12
    assert abs(chain_distance(y + y, _target(y, 0.125)) - 0.33740104) < 1.0e-7
    peaks = []
    for h in [0.001, 0.0005]:
        stages, stats = orbit(y + y, {n - 1: X, n: X}, 0.125, h)
        assert stats["forces"] == 4 * (len(stages) - 2) > 0
        assert stages[1][0] == h and stages[-1][0] == 0.125
        assert all(len(z) == 2 * n for _, z in stages)
        assert stats["max_rank"] <= max(2, max(z.shape[-1] for z in y))
        peaks.append(max(chain_distance(z, _target(y, u)) for u, z in stages))
    assert peaks[1] < peaks[0] < 0.001


def test_orbit_three_sites_and_closure():
    y = [np.array([1.0, 0.0, 0.0, 0.0]).reshape(1, 4, 1)] * 3
    assert orbit(y, {0: Z}, 0.2, 0.001) is None
    assert orbit(y, {1: np.diag([1, 1j])}, 0.2, 0.001) is None
    stages, _ = orbit(y, {0: X, 2: X * 1j}, 0.125, 0.001)
    for u, z in stages:
        p = -0.5 * np.expm1(-2 * u)
        expected = np.zeros((8, 8))
        expected[0, 0] = np.sqrt(1 - p)
        expected[5, 5] = np.sqrt(p)
        assert np.linalg.norm(matrix(z) - expected) < 0.001


@pytest.mark.parametrize("n", [5, 7])
def test_split_bound(n):
    for t in [0.001, 0.01, 0.1]:
        y, d = strang(n, 0.5, t)
        val = score(y, 0.5, t)
        assert val["error"] < d
        x = matrix(y)
        z = root(rho(n, 0.5, t))
        f = np.vdot(x, z)
        d2 = np.linalg.norm(x) ** 4 + 1 - 2 * (f * f).real
        assert abs(val["pair_error"] ** 2 - d2) < 1.0e-12
