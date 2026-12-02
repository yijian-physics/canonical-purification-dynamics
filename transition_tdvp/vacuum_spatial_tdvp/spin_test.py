"""Independent checks of the vacuum opening, block Galerkin reduction and tensor force."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix
from ..coherent import spin_interval_xbasis
from .spin import (
    Stats,
    energy,
    force,
    open_from_vacuum,
    positive_root,
    evolve,
    physical_mpo,
)
from .spin_native import native_open, velocity
from .spin_runs import cut_lower


def test_block_galerkin_cross_residual_orthogonal_to_all_local_variations():
    rng = np.random.default_rng(991)

    def positive():
        y = rng.normal(size=(4, 4))
        x = y @ y.T
        return x / np.linalg.norm(x)

    a, b = positive(), positive()
    da = force(a, energy(2), 0.0, Stats())
    db = force(b, energy(2), 0.0, Stats())
    x = np.kron(a, b)
    v = np.kron(da, b) + np.kron(a, db)
    defect = -energy(4) * (x @ x) - x @ v - v @ x
    assert np.linalg.norm(defect) > 0.001
    ds = defect.reshape(4, 4, 4, 4)
    np.testing.assert_allclose(np.einsum("iajb,ab->ij", ds, b), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.einsum("iajb,ij->ab", ds, a), 0.0, atol=1e-12)


def test_sparse_global_kraus_opening_converges_and_has_positive_branch():
    errors = []
    for h in (2**-8, 2**-10, 2**-12):
        x, _ = native_open(4, h, 3, 16)
        y = matrix(x)
        errors.append(np.linalg.norm(y - positive_root(spin_interval_xbasis(4, h))))
        assert np.linalg.eigvalsh(y)[0] >= -1e-13
        assert abs(np.linalg.norm(y) - 1) < 2e-13
    assert errors[2] < errors[1] / 8 < errors[0] / 64


def test_disjoint_fidelity_lower_versus_exact_numerical_signed_distance():
    b = open_from_vacuum(2, 0.125)
    blocks = [b] * 3
    small, windows = cut_lower((2, 2, 2), {2: b}, 0.125)
    exact = positive_root(spin_interval_xbasis(6, 0.125))
    distance = np.linalg.norm(matrix(physical_mpo(blocks)) - exact)
    assert windows == 1 and 0.01 < small <= distance + 1e-12
    bigger, nw = cut_lower((2,) * 16, {2: b}, 0.125)
    assert nw > 1 and bigger > small


@pytest.mark.parametrize("width", [1, 3])
def test_stored_trajectory_begins_at_vacuum_and_uses_four_smooth_forces(width):
    states, logs = evolve(width, stop=0.125)
    assert list(states)[0] == 0 and logs[2**-10]["stages"] == 0
    assert logs[0.125]["stages"] == 4 * logs[0.125]["steps"] > 0
    target = positive_root(spin_interval_xbasis(width, 0.125))
    assert np.linalg.norm(states[0.125] - target) < 3e-6


def test_connected_galerkin_force_on_complete_small_frame():
    x, _ = native_open(2, 0.01, 4, 4)
    f, report = velocity(x, 4, 100, 0.0, 1e-12)
    a = matrix(x).real
    expected = force(a, energy(2), 0.0, Stats())
    expected -= a * (a * expected).sum()
    np.testing.assert_allclose(matrix(f), expected, rtol=3e-9, atol=1e-10)
    assert report["projected_residual"] < 1e-9


def test_opening_and_generator_both_include_end_terms():
    x = open_from_vacuum(3, 0.027)
    np.testing.assert_allclose(x @ x, spin_interval_xbasis(3, 0.027), atol=2e-14)


def test_physical_conserved_diagonal_retraction_and_noop():
    from factor_tdvp.tangent_solver import matrix_to_mpo
    from .spin_balance import balance, relative_diagonal

    n = 3
    d = 2**n
    rng = np.random.default_rng(77)
    factor = np.eye(d) + 0.15 * rng.normal(size=(d, d))
    mat = factor @ factor.T
    mat /= np.linalg.norm(mat)
    x = matrix_to_mpo(mat, n)
    errdiag = matrix(relative_diagonal(x))
    np.testing.assert_allclose(
        errdiag, np.diag(d * np.diag(mat @ mat) - 1.0), atol=2e-14
    )
    y, receipt = balance(x, x.bond_dimension())
    assert receipt["accepted"] > 0 and receipt["after"] < 0.5 * receipt["before"]
    assert (
        np.linalg.eigvalsh(matrix(y)).min() > 0
        and abs(np.linalg.norm(matrix(y)) - 1) < 1e-14
    )
    vacuum_x = matrix_to_mpo(np.full((d, d), 1 / d), n)
    _, noop = balance(vacuum_x, 4)
    assert noop["accepted"] == 0
