"""Independent small-chain Sylvester oracles and a fixed-bond size check."""
from functools import reduce
from itertools import product

import numpy as np
from scipy.linalg import orth

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, mpo, tn
from transition_tdvp.projected import projected_force, projected_witness


Y = np.array([[0., -1j], [1j, 0.]])
PAULI = [mpo.I, mpo.X, Y, mpo.Z]


def _kron(mats):
    return reduce(np.kron, mats)


def test_projected_equation_against_independent_restricted_frame():
    n = 4
    factors = [mpo.I + .2 * PAULI[j % 3 + 1] for j in range(n)]
    x = _kron(factors)
    # Build an independent ambient basis from actual two-site variations.
    # The real coordinates imposed by Hermiticity are encoded by stacking
    # real/imaginary parts before orthogonalizing overlapping subspaces.
    variations = np.stack([_kron(factors[:j] + [p, q] + factors[j+2:]).ravel()
                           for j in range(n - 1) for p, q in product(PAULI, repeat=2)], axis=1)
    basis = orth(np.vstack((variations.real, variations.imag)))
    real, imag = np.split(basis, 2)
    b = (real + 1j * imag).T.reshape(-1, 2**n, 2**n)
    ab = x @ b + b @ x
    projected = (b.reshape(len(b), -1).conj() @ ab.reshape(len(b), -1).T).real
    rng = np.random.default_rng(109)
    raw = rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape)
    g = raw + raw.conj().T
    expected = np.linalg.solve(projected, (b.reshape(len(b), -1).conj() @ g.ravel()).real) @ b.reshape(len(b), -1)
    v, info = projected_force(matrix_to_mpo(x, n), matrix_to_mpo(g, n), rtol=1e-9)
    np.testing.assert_allclose(matrix(v).ravel(), expected, atol=2e-9)
    assert info["status"] == "converged"
    assert info["equation_status"] == "outside_tangent_or_support"
    assert info["full_residual"] > .1


def test_singular_equation_returns_minimum_norm_and_measures_missing_source():
    x = matrix_to_mpo(np.diag([1., 0.]), 1)
    g = matrix_to_mpo(np.array([[2., -1j], [1j, 3.]]), 1)
    v, info = projected_force(x, g, rtol=1e-10)
    np.testing.assert_allclose(matrix(v), [[1., -1j], [1j, 0.]], atol=1e-12)
    assert info["status"] == "inconsistent"
    np.testing.assert_allclose(info["full_residual_abs"], 3.)


def test_newton_witness_fits_fixed_root_and_bounds_its_negative_part():
    positive = _kron([mpo.I + .17 * Y, mpo.I - .11 * mpo.X])
    root = matrix_to_mpo(positive, 2)
    before = matrix(root)
    h = matrix_to_mpo(np.eye(4), 2)
    fitted, info = projected_witness(root, h, 4, rtol=1e-10)
    assert info["status"] == "converged" and info["updates"] > 0
    np.testing.assert_array_equal(before, matrix(root))
    np.testing.assert_allclose(matrix(fitted) @ matrix(fitted).conj().T, positive, atol=1e-10)
    root = matrix_to_mpo(np.diag([1., -.25]), 1)
    fitted, info = projected_witness(root, matrix_to_mpo(np.eye(2), 1), 1)
    assert .25 - 1e-12 <= info["witness_distance"] < info["initial_distance"]
    np.testing.assert_allclose(info["witness_distance"],
                               np.linalg.norm(matrix(root) - matrix(fitted) @ matrix(fitted).conj().T))


def test_fixed_bond_32_site_solve_uses_no_dense_chain_export(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Exponential dense chain export")

    monkeypatch.setattr(tn.MPS, "dense", forbidden)
    n = 32
    x = tn.MPS(n, max_bond=1)
    x.tensors = [(mpo.I / np.sqrt(2)).reshape(1, 4, 1) for _ in range(n)]
    rhs = tn.scale(x, 1.)
    rhs.tensors[2] = (mpo.Z / np.sqrt(2)).reshape(1, 4, 1)
    force, info = projected_force(x, rhs, mode="one", rtol=1e-10)
    assert info["dimension"] == 3*n + 1 and info["full_equation_resolved"]
    np.testing.assert_allclose(tn.norm(force), 2**(n/2 - 1), rtol=1e-10)
