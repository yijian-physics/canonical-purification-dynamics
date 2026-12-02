import numpy as np
import pytest
from scipy.linalg import expm
from . import bulk, gaussian_cmi, spatial_rank
from ..coherent import _spin_at, _CREATE


@pytest.mark.parametrize("gamma", [0.0, 0.25, 1.0])
def test_common_initial_response(gamma):
    for b in (1, 4, 8):

        def spectral(length):
            j = np.arange(1, length + 1)
            vals = 2 + gamma + 2 * np.cos(np.pi * j / (length + 1))
            return -np.dot(vals, np.log(vals))

        direct = 2 * spectral(b + 1) - spectral(b) - spectral(b + 2)
        assert abs(bulk.slope(b, gamma) - direct) < 4e-13


def test_shifted_gaussian_schmidt_tails_on_paired_sites():
    n, t, g = 4, 0.25, 0.7
    crea = [_spin_at(n, j, _CREATE, string=True).toarray() for j in range(n)]
    maps = [a + b for a, b in zip(crea, crea[1:])] + [np.sqrt(g) * a for a in crea]
    ident = np.eye(2**n)
    generator = np.zeros((4**n, 4**n))
    for j in maps:
        loss = j.T @ j
        generator += np.kron(j, j) - 0.5 * (np.kron(loss, ident) + np.kron(ident, loss))
    vacuum = np.zeros(4**n)
    vacuum[0] = 1
    rho = (expm(t * generator) @ vacuum).reshape(2**n, 2**n)
    eig, u = np.linalg.eigh(rho)
    root = (u * np.sqrt(np.maximum(eig, 0))) @ u.T
    np.testing.assert_allclose(
        spatial_rank.dense_tails(root, n, 16),
        spatial_rank.pump_tails(n, t, g, 16),
        atol=3e-13,
    )


def test_regulated_spin_covariance_on_small_cluster():
    # Tracing a larger detuned interval reproduces *both* effective endpoints.
    n, t, g = 3, 0.18, 1.0
    extended = bulk.spin_density(n + 2, t, g).reshape(2, 2**n, 2, 2, 2**n, 2)
    np.testing.assert_allclose(
        np.einsum("abcadc->bd", extended), bulk.spin_density(n, t, g)
    )


@pytest.mark.parametrize("gamma", [0.0, 1.0])
def test_positive_integral_matches_interval_entropies(gamma):
    for b in (1, 4, 8):
        t = 0.5
        values = [bulk.interval_entropy("pump", b + i, t, gamma) for i in range(3)]
        integral, quadrature = gaussian_cmi.cmi(b, t, gamma)
        assert integral > 0 and quadrature < 1e-10
        assert abs(integral - (2 * values[1] - values[0] - values[2])) < 2e-13


def test_gaussian_rate_and_exponential_slope():
    a, theta, c = gaussian_cmi.locality_parameters(0.2, 1.0)
    assert 0 < a < 1 and theta > 0 and c > 0
    inverse_length = 2 * np.arccosh(1.5)
    ratio = bulk.slope(48, 1.0) / bulk.slope(47, 1.0)
    assert np.exp(-inverse_length) * 0.9 < ratio < np.exp(-inverse_length)
