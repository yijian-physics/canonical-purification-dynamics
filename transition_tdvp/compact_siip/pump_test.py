import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from ..general_offcritical.pump_signed import product_gram
from ..offcritical_siip.pump_study import dense_root
from .pump import Pump
from .pump_seed import band_grams, coefficients


def test_banded_ladders_and_cross_match_complex_global_products():
    n = 5
    rng = np.random.default_rng(17)
    a = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
    x = matrix_to_mpo(a + a.conj().T, n, 16)
    words = np.tile(np.eye(2), (n, n, 1, 1))
    for j in range(n):
        words[j, :j] = np.diag([1.0, -1.0])
        words[j, j] = [[0.0, 0.0], [1.0, 0.0]]
    mask = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) <= 2
    for actual, expected in zip(band_grams(x, 2), product_gram(x, words)):
        np.testing.assert_allclose(actual[mask], expected[mask], rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("gamma", (0.0, 1.0))
def test_opening_is_positive_and_matches_physical_dense_channel(gamma):
    from .pump_study import signed_opening

    x, r = signed_opening(4, gamma, 0.001, 16)
    np.testing.assert_allclose(matrix(x), dense_root(4, 0.001, gamma), atol=2e-12)
    assert np.linalg.eigvalsh(matrix(x)).min() > -1e-12
    if gamma == 0:
        np.testing.assert_allclose(
            coefficients(x, 0.0, 3) @ np.array([1, -1, 1, -1]), 0, atol=2e-12
        )


def test_separate_root_source_matches_fused_rail():
    from ..pump_scaling.kernels import make_space
    from ..offcritical_siip.pump import projected_rhs
    from .pump import projected_source

    rng = np.random.default_rng(42)
    a = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    x = matrix_to_mpo(a + a.conj().T, 4, 16)
    space = make_space(x)
    for gamma in (0.0, 1.0):
        np.testing.assert_allclose(
            projected_source(x, space, gamma),
            projected_rhs(x, space, gamma),
            atol=1e-12,
        )


@pytest.mark.parametrize("gamma", (0.0, 1.0))
def test_factor_opening_positive_after_actual_truncation(gamma):
    from .pump import factor_opening

    x, rec = factor_opening(5, gamma, 0.0001, 9)
    a = matrix(x)
    np.testing.assert_allclose(a, a.conj().T, atol=2e-14)
    assert np.linalg.eigvalsh(a).min() > -1e-14
    assert x.bond_dimension() <= 9
    assert (
        np.linalg.norm(a - dense_root(5, 0.0001, gamma))
        <= rec["signed_opening_bound"] + 1e-12
    )


def test_fixed_band_rails_encode_same_full_rotation():
    from .pump_seed import band_rails, unpack
    from ..vacuum_spatial_tdvp.pump_spatial import pair_ops
    from ..projected import _COORDS
    from ..pump_scaling.kernels import make_space
    from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action

    rng = np.random.default_rng(22)
    x, _ = Pump(8).open(0.21, 12, 16)
    space = make_space(x)
    band = rng.normal(size=(8, 5))
    for d in (1, 2):
        band[d:, 2 - d] = band[:-d, 2 + d]
    direct = [
        np.einsum("ps,lsir->lpir", _COORDS.conj(), w) for w in pair_ops(8, unpack(band))
    ]
    np.testing.assert_allclose(
        encode_action(space.frame, list(band_rails(band)), x),
        encode_action(space.frame, direct, x),
        atol=3e-13,
    )


def test_positive_opening_can_use_the_force_budget_via_the_public_profile():
    from .__main__ import setup
    from .pump import factor_opening
    from .tensor import distance

    model, cfg = setup("pump", 8, 1.0, cap=12, open_at_work_bond=True)
    x, info = model.open(cfg.opening, cfg.cap, 24)
    expected, _ = factor_opening(8, 1.0, cfg.opening, 24)
    assert cfg.cap < info["stored_bond"] <= 24
    assert distance(x, expected) < 1e-12
