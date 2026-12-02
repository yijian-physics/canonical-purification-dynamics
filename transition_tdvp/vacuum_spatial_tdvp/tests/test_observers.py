"""Independent signed-score calibration including singular and wrong-branch cases."""

import numpy as np
import pytest
from scipy.linalg import expm, hadamard

from factor_tdvp.tangent_solver import matrix_to_mpo, tn
from transition_tdvp.coherent import make_fermion, make_s120, spin_interval_xbasis
from transition_tdvp.vacuum_spatial_tdvp.observer_symmetry import scores
from transition_tdvp.vacuum_spatial_tdvp.observers import (
    _feature_values,
    _spin_dense_root,
    score,
)


@pytest.mark.parametrize("model", ["pump", "s120"])
def test_dense_observer_against_direct_lindblad(model):
    n = 3
    t = 0.19
    d = 1 << n
    physical = make_fermion(n) if model == "pump" else make_s120(n)
    unit = np.eye(d * d)
    generator = np.column_stack([physical.rhs(u.reshape(d, d)).ravel() for u in unit])
    rho = (expm(generator * t) @ physical.initial_density.ravel()).reshape(d, d)
    val, u = np.linalg.eigh(rho)
    reference = (u * np.sqrt(np.maximum(val, 0))) @ u.T
    # For the pump the dark kernel is exact, while diagonalizing the dense
    # Lindblad output introduces a spurious sqrt(machine epsilon) floor.
    actual = score(model, t, matrix_to_mpo(reference, n))
    assert actual["signed_actual"] < 2e-8
    negative = score(model, t, matrix_to_mpo(-reference, n))
    assert abs(negative["signed_actual"] - 2) < 2e-8
    np.testing.assert_allclose(reference @ reference, rho, atol=3e-14)


def test_one_spin_small_opening_relative_accuracy():
    # Two boundary jumps X at N=1 make p1=(1-exp(-4t))/2.
    t = 1e-20
    actual = score("s120", t, tn.vacuum(1))["signed_actual"]
    p1 = -np.expm1(-4 * t) / 2
    exact = np.hypot(np.sqrt(p1), p1 / (1 + np.sqrt(1 - p1)))
    assert abs(actual - exact) < 1e-15
    f = _feature_values(0.041)
    s = np.arange(3)
    np.testing.assert_allclose(
        f @ f.T, np.exp(-0.082 * (s[:, None] - s) ** 2), atol=3e-16
    )


@pytest.mark.parametrize("model", ["pump", "s120"])
def test_spatial_interval_contains_signed_distance_for_indefinite_input(model):
    n = 5
    t = 0.047
    rng = np.random.default_rng(29)
    d = 1 << n
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    a /= np.linalg.norm(a)
    x = matrix_to_mpo(a, n)
    direct = score(model, t, x)
    inter = score(model, t, x, dense_limit=1, pump_cap=12, sector_limit=20)
    assert inter["signed_actual"] is None
    assert (
        inter["signed_lower"] - 2e-12
        <= direct["signed_actual"]
        <= inter["signed_upper"] + 2e-12
    )


def test_sector_omission_and_wrong_sign_reference():
    n = 6
    t = 0.007
    d = 1 << n
    target = _spin_dense_root(n, t)
    bad = matrix_to_mpo(-target, n)
    measured = score("s120", t, bad, basis="x", dense_limit=2, sector_limit=22)
    assert measured["sector_order"] == 2
    u = hadamard(d) / np.sqrt(d)
    diagonal = np.diag(u @ spin_interval_xbasis(n, t) @ u)
    count = np.unpackbits(np.arange(d, dtype=np.uint8)[:, None], axis=1).sum(axis=1)
    assert abs(sum(diagonal[count > 2]) - measured["sector_omitted_weight"]) < 1e-14
    assert measured["signed_lower"] > 1.96
    assert measured["signed_upper"] >= 2 - 4e-12


def test_symmetry_estimator_works_for_nonsymmetric_numerical_state():
    rng = np.random.default_rng(71)
    a, b = rng.normal(size=(2, 2)), rng.normal(size=(16, 16))
    b = b + 1j * rng.normal(size=b.shape)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    n = 5
    t = 0.111
    truth = np.linalg.norm(np.kron(a, b) - _spin_dense_root(n, t))
    row = next(scores(n, t, {"non-symmetric": [a, b]}, tilesize=7))
    assert abs(row["signed_reference_distance"] - truth) < 1e-12
    assert row["signed_lower"] <= truth <= row["signed_upper"]


def test_kraus_svd_fallback(monkeypatch):
    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", fail)
    y = _spin_dense_root(3, 0.5)
    np.testing.assert_allclose(y @ y, spin_interval_xbasis(3, 0.5), atol=3e-15)


def test_marginal_fidelity_bounds_signed_root_without_a_positive_input():
    from transition_tdvp.vacuum_spatial_tdvp.observer_connected import (
        local_fidelity_lower,
    )

    rng = np.random.default_rng(49)
    n, t = 6, 0.31
    d = 1 << n
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    a *= 0.7 / np.linalg.norm(a)
    x = matrix_to_mpo(a, n)
    # A generic nonsymmetric, unnormalized complex operator is a valid test.
    lower, i = local_fidelity_lower(x, t, width=3)
    actual = np.linalg.norm(a - _spin_dense_root(n, t))
    assert 0.05 < lower < actual and 0 <= i < n - 2


def test_exterior_laplace_score_preserves_off_sector_and_dark_signs():
    from transition_tdvp.vacuum_spatial_tdvp.observer_pump_dense import (
        exterior_sectors,
        subtract_principal,
    )

    n = 6
    spec = exterior_sectors(n)
    for t in (0.0, 1e-6, 0.125, 32.0):
        target = make_fermion(n).reference_root(t)
        error = target + 0j
        error[0, -1] += 0.03j
        subtract_principal(error, t, spec)
        assert abs(np.linalg.norm(error) - 0.03) < 1e-13


def test_product_sector_observer_on_positive_and_reversed_blocks():
    from transition_tdvp.vacuum_spatial_tdvp.observer_product import sector_score
    from transition_tdvp.vacuum_spatial_tdvp.spin import vacuum

    n, t = 6, 0.005
    blocks = [vacuum(2), -vacuum(4)]
    actual = np.linalg.norm(np.kron(*blocks) - _spin_dense_root(n, t))
    interval = sector_score(n, t, blocks, 22)
    assert interval["signed_lower"] <= actual <= interval["signed_upper"]
    assert interval["signed_lower"] > 1.95
