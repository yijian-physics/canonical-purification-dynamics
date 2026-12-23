"""Independent dense checks for the marginal, gate orientation, and native fitting rule."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from .core import apply, fit, geometry, physical_marginal, update


def partial(rho, n, left, width):
    a, b, c = 2**left, 2**width, 2 ** (n - left - width)
    return np.einsum("aicajc->ij", rho.reshape(a, b, c, a, b, c))


def test_physical_marginal_of_complex_nonsymmetric_amplitude():
    rng = np.random.default_rng(190)
    a = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    a /= np.linalg.norm(a)
    state = matrix_to_mpo(a, 4)
    for left, width in [(0, 1), (1, 2), (2, 2), (0, 4)]:
        expected = partial(a @ a.conj().T, 4, left, width)
        np.testing.assert_allclose(
            physical_marginal(state, left, width), expected, atol=6e-15
        )


def test_full_active_window_preserves_positive_branch_and_native_normalization():
    rng = np.random.default_rng(203)
    u = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    root = u @ u.conj().T
    root /= np.linalg.norm(root)
    state = matrix_to_mpo(root, 3)
    z = np.diag([1, -1] * 4)
    channel = lambda rho, offset: 0.8 * rho + 0.2 * z @ rho @ z
    post = channel(root @ root, 0)
    values, basis = np.linalg.eigh(post)
    exact = (basis * np.sqrt(values)) @ basis.conj().T
    r = update(state, 2, 1, channel, 3, 3, 16)
    assert r["fit_residual"] < 2e-11
    np.testing.assert_allclose(matrix(state), exact, atol=5e-12)
    np.testing.assert_allclose(np.linalg.norm(matrix(state)), 1, atol=1e-14)


def test_proper_window_applies_a_unitary_on_doubled_site_rows():
    rng = np.random.default_rng(81)
    a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    x = a @ a.conj().T
    x /= np.linalg.norm(x)
    p = x @ x
    z = np.diag([1, -1] * 4)
    gate = fit(p, 0.65 * p + 0.35 * z @ p @ z, 1, 2)
    full = gate.act(np.eye(16).reshape(1, 16, 16))[0]
    np.testing.assert_allclose(full.conj().T @ full, np.eye(16), atol=8e-14)
    state = matrix_to_mpo(x, 3)
    apply(state, 1, 2, gate, 16)
    expected = (tn.to_interleaved(x, 3).reshape(4, 16) @ full.T).ravel()
    np.testing.assert_allclose(state.dense(), expected, atol=6e-14)
    assert geometry(6, 5, 1, 3, 5) == (3, 3, 1, 5)
    with pytest.raises(ValueError):
        geometry(6, 5, 2, 3, 4)
