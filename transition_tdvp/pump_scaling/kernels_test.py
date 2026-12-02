"""Exact tensor-kernel checks, including complex gauges of Hermitian roots."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import tn, matrix
from cp_accuracy_refinement import hermitian_round
from ..projected import _COORDS
from ..spcg_galerkin_scaling.charge_frame import make_space as legacy_space
from .kernels import make_space, round_root, round_force


def sample(complex_gauge=False):
    rng = np.random.default_rng(329)
    x = tn.MPS(4, max_bond=8)
    ranks = (1, 4, 8, 4, 1)
    x.tensors = [
        np.einsum("ps,apb->asb", _COORDS, rng.normal(size=(ranks[j], 4, ranks[j + 1])))
        for j in range(4)
    ]
    x.center = 3
    if complex_gauge:
        phases = np.exp(1j * np.arange(4) * 0.7)
        x.tensors[0] = x.tensors[0] * phases
        x.tensors[1] = x.tensors[1] / phases[:, None, None]
    return x


@pytest.mark.parametrize("complex_gauge", [False, True])
@pytest.mark.parametrize("cap", [2, 4, 8])
def test_round_root_matches_hermitian_svd_and_actual_distance(complex_gauge, cap):
    x = sample(complex_gauge)
    old = hermitian_round(x, cap, normalize=True)
    new, cut = round_root(x, cap)
    np.testing.assert_allclose(matrix(new), matrix(old), atol=2e-12, rtol=2e-12)
    exact = np.linalg.norm(matrix(x) / tn.norm(x) - matrix(new))
    assert abs(exact - cut) < 2e-12
    assert np.linalg.norm(matrix(new) - matrix(new).conj().T) < 1e-12


def test_force_keeps_magnitude_and_zero():
    x = sample()
    np.testing.assert_allclose(
        matrix(round_force(x, 4)), matrix(hermitian_round(x, 4)), atol=3e-11
    )
    zero = tn.scale(x, 0.0)
    assert tn.norm(round_force(zero, 4)) == 0


@pytest.mark.parametrize("complex_gauge", [False, True])
def test_fast_space_projects_same_physical_subspace(complex_gauge):
    x = sample(complex_gauge)
    old, new = legacy_space(x), make_space(x)
    assert old.dimension == new.dimension
    target = sample()
    np.testing.assert_allclose(
        matrix(new.project(target)), matrix(old.project(target)), atol=2e-10, rtol=2e-12
    )
    rng = np.random.default_rng(14)
    v = rng.normal(size=new.dimension)
    np.testing.assert_allclose(new.encode(new.decode(v)), v, atol=2e-12)


@pytest.mark.parametrize("complex_gauge", [False, True])
def test_real_rail_sylvester_action_matches_dense_equation(complex_gauge):
    from factor_tdvp.tangent_solver import matrix_to_mpo
    from .kernels import sylvester_action

    x = sample(complex_gauge)
    space = make_space(x)
    v = np.random.default_rng(46).normal(size=space.dimension)
    physical = matrix(space.decode(v))
    lhs = matrix(x) @ physical + physical @ matrix(x)
    expected = space.encode(matrix_to_mpo(lhs, x.n, 16))
    np.testing.assert_allclose(
        sylvester_action(space, x)(v), expected, atol=2e-10, rtol=2e-12
    )


def test_even_y_rounding_preserves_exact_reality_at_low_rank():
    from .kernels import round_real_symmetric

    x = sample(complex_gauge=True)
    for cap in (2, 4, 8):
        y = matrix(round_real_symmetric(x, cap))
        np.testing.assert_allclose(y.imag, 0.0, atol=2e-14)
        np.testing.assert_allclose(y, y.T, atol=2e-14)
        assert abs(np.linalg.norm(y) - 1) < 1e-12


def test_real_support_matches_dense_physical_symmetry_projection_at_full_rank():
    from .kernels import real_support
    from ..vacuum_spatial_tdvp.pump_spatial import empty_dark

    x = sample(complex_gauge=True)
    y, change, info = real_support(x, 16)
    p = matrix(empty_dark(x.n))
    target = p @ matrix(x).real @ p
    target = (target + target.T) / 2
    target /= np.linalg.norm(target)
    np.testing.assert_allclose(matrix(y), target, atol=2e-12, rtol=2e-12)
    assert abs(change - np.linalg.norm(matrix(x) - target)) < 2e-11
    assert abs(info["reality_displacement"] - np.linalg.norm(matrix(x).imag)) < 2e-10


def test_direct_tangent_rounding_matches_physical_roundtrip():
    from .kernels import round_tangent

    space = make_space(sample())
    v = np.random.default_rng(26).normal(size=space.dimension)
    for cap in (2, 4, 8):
        expected = round_force(space.decode(v), cap)
        actual = round_tangent(space, v, cap)
        np.testing.assert_allclose(
            matrix(actual), matrix(expected), atol=2e-12, rtol=2e-12
        )


def test_relative_rounding_budget_and_rank_selection():
    from .kernels import round_tangent

    # A dominant product plus a small correlated Hermitian perturbation.
    x = tn.add(tn.vacuum(4), tn.scale(sample(), 1e-6))
    full, full_cut = round_root(x, 16)
    loose, cut = round_root(x, 16, relative_tol=1e-3)
    assert loose.bond_dimension() < full.bond_dimension()
    actual = np.linalg.norm(matrix(loose) - matrix(x) / tn.norm(x))
    assert abs(cut - actual) < 1e-12 and cut <= 1e-3
    # Force truncation controls unnormalized relative distance.
    f = round_force(x, 16, relative_tol=1e-3)
    assert np.linalg.norm(matrix(f) - matrix(x)) / tn.norm(x) <= 1e-3
    space = make_space(sample())
    v = space.encode(x)
    source = space.decode(v)
    rounded = round_tangent(space, v, 16, relative_tol=0.1)
    assert np.linalg.norm(matrix(rounded) - matrix(source)) / tn.norm(source) <= 0.1


def test_finite_cap_reports_actual_error_even_above_tolerance():
    x = sample()
    y, cut = round_root(x, 2, relative_tol=1e-8)
    actual = np.linalg.norm(matrix(y) - matrix(x) / tn.norm(x))
    assert cut > 1e-8
    assert abs(cut - actual) < 2e-12
    with pytest.raises(ValueError):
        round_root(x, 4, relative_tol=-1)


def test_force_discard_diagnostic_needs_no_extra_norm_sweep():
    from .kernels import round_tangent

    space = make_space(sample())
    v = np.random.default_rng(121).normal(size=space.dimension)
    y, info = round_tangent(space, v, 2, return_info=True)
    raw = matrix(space.decode(v))
    actual = np.linalg.norm(raw - matrix(y))
    assert abs(actual - info["force_cut_norm"]) < 2e-12
    assert abs(actual / np.linalg.norm(raw) - info["force_cut_relative"]) < 2e-12
    assert abs(np.linalg.norm(raw) - info["force_input_norm"]) < 2e-12
