from decimal import Decimal
from unittest.mock import patch

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from factor_tdvp.tangent_solver import matrix
from ..coherent import make_fermion
from .pump import PumpRoot, basis_rows, rates
from .pump_enclosure import step_upper, hole_upper
from .pump_holes import hole_mpo
from .pump_schmidt import _minors, schmidt_mpo


def test_rate_basis_reconstructs_physical_gram():
    for n in (1, 5, 16):
        c = np.eye(n)[:-1] + np.eye(n, k=1)[:-1]
        u = basis_rows(n, np.arange(n))
        np.testing.assert_allclose((u * rates(n)) @ u.T, c.T @ c, atol=1e-13)
        np.testing.assert_allclose(u.T @ u, np.eye(n), atol=1e-14)
        assert rates(n)[0] == 0.0


def test_root_is_sole_state_and_opens_from_vacuum():
    x = PumpRoot.vacuum(15)
    with patch(
        "numpy.linalg.eigh", side_effect=AssertionError("unexpected spectral solve")
    ):
        tiny = x.advance(1e-27)
        y = tiny.advance(1e8)
        opened = y.advance(0.125, dark_rate=0.5)
    assert np.count_nonzero(tiny.filled) == 14
    assert y.empty[0] == 1 and y.filled[0] == 0
    assert opened.filled[0] > 0
    assert step_upper(y, opened, 0.125, 0.5) < Decimal("1e-14")
    assert y.stationary_distance() == 0.0
    assert not x.empty.flags.writeable
    for bad in (-1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            x.advance(bad)


def test_interval_detects_perturbed_old_root_instead_of_using_vacuum():
    a = PumpRoot([0.32, 0.87], [0.71, 0.15])
    b = a.advance(0.3)
    bad = PumpRoot(b.empty, [b.filled[0] + 0.1, b.filled[1]])
    assert step_upper(a, b, 0.3) < Decimal("1e-15")
    ua, ub = b.pairs()
    va, vb = bad.pairs()
    chord = np.linalg.norm(
        np.kron([ua[0], ub[0]], [ua[1], ub[1]])
        - np.kron([va[0], vb[0]], [va[1], vb[1]])
    )
    assert float(step_upper(a, bad, 0.3)) >= chord - 2e-15


def test_physical_generator_control_and_fermionic_basis_sign():
    # Independent Jordan–Wigner open-chain Liouvillian action.
    n, t = 4, 0.73
    model = make_fermion(n)
    I = sparse.eye(2**n)
    generator = sum(
        sparse.kron(j, j.conj()) - 0.5 * (sparse.kron(k, I) + sparse.kron(I, k.T))
        for j, k in model._jumps
    ).tocsr()
    rho = expm_multiply(t * generator, model.initial_density.ravel()).reshape(
        2**n, 2**n
    )
    y, receipt = schmidt_mpo(PumpRoot.vacuum(n).advance(0.3).advance(t - 0.3), 16)
    A = matrix(y)
    np.testing.assert_allclose(A @ A.T, rho, atol=7e-14)
    np.testing.assert_allclose(A, model.reference_root(t), atol=7e-14)
    assert receipt["signed_export_upper"] < 1e-14


@pytest.mark.parametrize("cap", [3, 8, 16, 32])
def test_schmidt_tail_bounds_cover_stored_root(cap):
    n, t = 6, 8.0
    y, r = schmidt_mpo(PumpRoot.vacuum(n).advance(t), cap)
    error = np.linalg.norm(matrix(y) - make_fermion(n).reference_root(t))
    assert r["cut_lower"] - 2e-12 <= error <= r["signed_export_upper"] + 2e-12


def test_cross_cut_spectrum_resolves_small_hole_probabilities():
    from .pump_schmidt import cut_lower_bound, cut_minorities
    from .pump_audit import _dense_cut_spectra

    n, t, cap = 8, 128.0, 32
    root = PumpRoot.vacuum(n).advance(t)
    estimate = cut_lower_bound(cut_minorities(root.slater_orbitals()), cap)
    dense = max(np.linalg.norm(v[cap:]) for v in _dense_cut_spectra(n, t))
    assert abs(estimate - dense) < 5e-15


def test_batched_minors_including_shared_pivot_signs():
    rng = np.random.default_rng(82)
    mat = rng.normal(size=(12, 12)) + np.eye(12) * 4
    rows = np.array([[0, 1, 2, 4, 7, 8], [0, 1, 4, 5, 7, 9], [0, 1, 4, 7, 9, 10]])
    cols = np.array([[0, 1, 2, 4, 7, 11], [0, 1, 3, 4, 7, 8]])
    direct = np.array([[np.linalg.det(mat[np.ix_(i, j)]) for j in cols] for i in rows])
    np.testing.assert_allclose(_minors(mat, rows, cols), direct, rtol=1e-12)


def test_positive_late_export_and_declared_resource_limit():
    root = PumpRoot.vacuum(6).advance(36.0)
    m, row = hole_mpo(root)
    assert row["kept"] == [0, 1] and row["stored_bond"] == 20
    a = matrix(m)
    np.testing.assert_allclose(a, a.T, atol=1e-15)
    assert np.linalg.eigvalsh(a).min() > -1e-14
    bound = hole_upper(root, 1e-4, row, m)
    error = np.linalg.norm(a - make_fermion(6).reference_root(36.0))
    assert error <= float(bound["export_upper"]) + 2e-15
    m.tensors[0][0, 0, 0] += 0.1
    with pytest.raises(ValueError, match="binary physical cores"):
        hole_upper(root, 1e-4, row, m)
    out, bad = hole_mpo(PumpRoot.vacuum(128).advance(0.001), max_bond=32)
    assert out is None and bad["status"] == "resource_limit"
