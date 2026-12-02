import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from ..offcritical_siip.spin import local_channel
from ..offcritical_siip.spin_score import dense_root
from ..unified_siip.solver import SolverConfig
from .spin import Adapter


def test_spin_force_matches_independent_dense_sylvester_source():
    n, t = 3, 0.1
    spin = Adapter(n=n)
    X = dense_root(n, t, spin.gamma)
    x = matrix_to_mpo(X, n, 4)
    dt = 1e-6
    source = (
        local_channel(n, t + dt, spin.gamma) - local_channel(n, t - dt, spin.gamma)
    ) / (2 * dt)
    force, info = spin.force(x, t, 4, 12, SolverConfig(iterations=100, rtol=1e-10))
    F = matrix(force)
    assert info["converged"]
    assert np.linalg.norm(X @ F + F @ X - source) / np.linalg.norm(source) < 1e-8


def test_excitation_row_bound_and_signed_comparator():
    from ..coherent_long_time import tdvp
    from ..offcritical_siip.spin import channel
    from factor_tdvp.tangent_solver import tn
    from .spin_bound import bound, row_bound

    spin = Adapter(n=4, gamma=1.0)
    exact = dense_root(4, 0.08, 1.0)
    # A signed perturbation tests the witness term independently of X squared.
    vals, basis = np.linalg.eigh(exact)
    vals[0] *= -1
    vals[-1] *= 0.99
    vals /= np.linalg.norm(vals)
    perturb = (basis * vals) @ basis.T
    x = matrix_to_mpo(perturb, 4, 16)
    res = tn.add(tdvp.multiply(x, x), channel(spin.initial(), 0.08, 1.0), beta=-1)
    assert row_bound(res) + 1e-12 >= np.linalg.norm(matrix(res), ord="nuc")
    out = bound(x, 0.08, 1.0, window=4)
    assert np.linalg.norm(perturb - exact) <= out["upper"] + 1e-12


def test_full_window_gram_matches_dense_root():
    from .spin_window_score import comparator

    for t in (0.08056758528303201, 0.125):
        full = comparator(4, t, 4, 16)
        assert np.linalg.norm(matrix(full) - dense_root(4, t, 1.0)) < 2e-12
