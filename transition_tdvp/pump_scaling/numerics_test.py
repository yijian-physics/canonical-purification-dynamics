import numpy as np
import pytest

from .numerics import Correction, refine


@pytest.mark.parametrize("scale", [1.0, 1e-80, 1e80])
def test_relative_range_solve(scale):
    k = scale * np.diag([0.2, 1.0, 3.0])
    b = scale * np.array([1.0, 2.0, 3.0])
    v, r = refine(
        lambda x: k @ x,
        b,
        np.zeros(3),
        Correction(iterations=3, trust=None, rtol=1e-10),
    )
    np.testing.assert_allclose(k @ v, b, atol=abs(scale) * 1e-10, rtol=1e-10)
    assert r["converged"]


def test_bounded_range_correction_avoids_invisible_null_growth():
    k = np.diag([1.0, 1e-10])
    seed = np.array([1.0, 0.0])
    b = np.array([1.01, 1e-5])
    free, _fr = refine(
        lambda x: k @ x, b, seed, Correction(iterations=2, trust=None, rtol=1e-12)
    )
    bounded, br = refine(
        lambda x: k @ x, b, seed, Correction(iterations=2, trust=0.1, rtol=1e-12)
    )
    assert np.linalg.norm(free - seed) > 1e3
    assert np.linalg.norm(bounded - seed) <= 0.1 * (1 + 1e-12)
    assert br["trust_active"] and br["residual"] < np.linalg.norm(b - k @ seed)
    assert not br["converged"]


def test_zero_correction_is_explicit_predictor_ablation():
    seed = np.array([1.0, 2.0])
    out, info = refine(lambda x: 2 * x, np.zeros(2), seed, Correction(iterations=0))
    np.testing.assert_array_equal(out, seed)
    assert info["iterations"] == 0 and not info["converged"]


@pytest.mark.parametrize("n,gamma", [(3, 0.0), (3, 1.0), (4, 0.0), (4, 1.0)])
@pytest.mark.parametrize("method", ["gaussian", "measured", "hybrid"])
def test_pair_lift_matches_dense_sylvester_on_noncommuting_gaussian(n, gamma, method):
    from factor_tdvp.tangent_solver import matrix

    from ..offcritical_siip.pump_test import dense_rhs
    from ..scalable_siip.pump import gaussian_train
    from ..vacuum_spatial_tdvp.pump_spatial import (
        bright,
        gain,
        moments_sweep,
        pair_action,
    )
    from .numerics import coefficient_gaussian, coefficient_hybrid

    rng = np.random.default_rng(192 + n)
    basis = bright(n) if gamma == 0 else np.eye(n)
    m = basis.shape[1]
    rotation = np.linalg.qr(rng.normal(size=(m, m)))[0]
    modes = basis @ rotation
    occupation = np.linspace(0.12, 0.83, m)
    if gamma == 0:
        modes = np.column_stack((modes, (-1.0) ** np.arange(n) / np.sqrt(n)))
        occupation = np.r_[occupation, 0.0]
    x, _ = gaussian_train(modes, np.sqrt(occupation), np.sqrt(1 - occupation), 64)
    c, _ = moments_sweep(x)
    g = gain(n) + gamma * np.eye(n)
    assert np.linalg.norm(c @ g - g @ c) > 0.1
    k, info = (
        coefficient_hybrid(x, gamma)
        if method == "hybrid"
        else coefficient_gaussian(x, gamma, method == "measured")
    )
    X, F = matrix(x), matrix(pair_action(x, k))
    rhs = dense_rhs(n, gamma, X @ X)
    assert np.linalg.norm(X @ F + F @ X - rhs) < 1e-12 * np.linalg.norm(rhs)
    assert info["pair_covariance_defect"] < 1e-12


def test_measured_cross_matches_covariance_velocity_off_gaussian_manifold():
    from factor_tdvp.tangent_solver import matrix_to_mpo, tn

    from ..vacuum_spatial_tdvp.pump_spatial import gain, moments_sweep, pair_action
    from .numerics import coefficient_gaussian

    rng = np.random.default_rng(11)
    a = rng.normal(size=(8, 8))
    root = a @ a.T
    root /= np.linalg.norm(root)
    x = matrix_to_mpo(root, 3, 16)
    c, _ = moments_sweep(x)
    g = gain(3) + np.eye(3)
    k, info = coefficient_gaussian(x, 1.0, measured=True)
    f = pair_action(x, k)
    eps = 1e-6
    dc = (
        moments_sweep(tn.add(x, f, beta=eps))[0]
        - moments_sweep(tn.add(x, f, beta=-eps))[0]
    ) / (2 * eps)
    np.testing.assert_allclose(dc, g - (g @ c + c @ g) / 2, atol=2e-8, rtol=2e-8)
    assert info["pair_covariance_defect"] < 1e-12


@pytest.mark.parametrize("method", ["gaussian", "hybrid"])
def test_empty_pumped_mode_requires_separate_rank_opening(method):
    from factor_tdvp.tangent_solver import tn

    from .numerics import coefficient_gaussian, coefficient_hybrid

    with pytest.raises(ArithmeticError, match="rank opening"):
        (coefficient_gaussian if method == "gaussian" else coefficient_hybrid)(
            tn.vacuum(3), 1.0
        )


def test_hybrid_preserves_signed_commuting_response():
    from factor_tdvp.tangent_solver import matrix_to_mpo

    from .numerics import coefficient_hybrid

    # A negative hole amplitude must be damped, even though C is positive.
    x = matrix_to_mpo(np.diag([-0.02, np.sqrt(1 - 0.02**2)]), 1, 1)
    k, info = coefficient_hybrid(x, 1.0)
    assert k[0, 0] < 0
    np.testing.assert_allclose(k[0, 0], -0.02 / (2 * np.sqrt(1 - 0.02**2)))
    assert info["pair_noncommuting_correction"] == 0
