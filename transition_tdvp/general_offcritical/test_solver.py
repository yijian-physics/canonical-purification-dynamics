"""Checks for the short recurrence, the fused generic source and the cluster reference."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix_to_mpo, matrix
from ..pump_scaling.kernels import make_space
from .solver import solve, SolverConfig
from .mpo import GeneratorSource
from .cluster_study import reference, generator, I, X, Z


@pytest.mark.parametrize("scale", [1e-80, 1.0, 1e80])
def test_symmetric_indefinite_relative_residual(scale):
    rng = np.random.default_rng(212)
    q, _ = np.linalg.qr(rng.normal(size=(9, 9)))
    a = scale * ((q * np.linspace(-2, 2, 9)) @ q.T)
    b = a @ rng.normal(size=9)
    v, info = solve(lambda z: a @ z, b, config=SolverConfig(iterations=24, rtol=1e-10))
    assert info["converged"]
    assert np.linalg.norm(b - a @ v) < 1e-10 * np.linalg.norm(b)
    assert info["relative_residual"] == pytest.approx(
        np.linalg.norm(b - a @ v) / np.linalg.norm(b)
    )


def test_tiny_source_is_not_mistaken_for_a_stationary_state():
    x, result = solve(lambda v: v, [1e-200, 0.0])
    assert x[0] == 1e-200 and result["matvecs"] >= 2


def test_warm_nullspace_and_incompatible_source():
    a = np.diag([1.0, 0.0])
    v, z = solve(lambda x: a @ x, [2.0, 0.0], initial=[0.0, 0.3])
    np.testing.assert_allclose(v, [2.0, 0.3])
    assert z["converged"]
    v, z = solve(lambda x: a @ x, [0.0, 1.0])
    assert not z["converged"] and z["relative_residual"] == 1.0


def test_generic_generator_and_independent_trajectory():
    n = 4

    def word(ops):
        result = np.ones((1, 1))
        for op in ops:
            result = np.kron(result, op)
        return result

    jumps = []
    for j in range(n):
        jumps.append(
            (
                0.8,
                word([X if i == j else Z if abs(i - j) == 1 else I for i in range(n)]),
            )
        )
        jumps.append((0.4, word([Z if i == j else I for i in range(n)])))

    def rhs(rho):
        return sum(rate * (k @ rho @ k - rho) for rate, k in jumps)

    rng = np.random.default_rng(73)
    a = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    root = a @ a.conj().T
    root /= np.linalg.norm(root)
    x = matrix_to_mpo(root, n, 16)
    space = make_space(x)
    b = GeneratorSource(generator(n))(x, space)
    np.testing.assert_allclose(
        b, space.encode(matrix_to_mpo(rhs(root @ root), n, 16)), atol=3e-13
    )
    t, h = 0.6, 1e-5
    root = matrix(reference(n, t))
    velocity = (matrix(reference(n, t + h)) - matrix(reference(n, t - h))) / (2 * h)
    np.testing.assert_allclose(
        velocity @ root + root @ velocity, rhs(root @ root), atol=4e-11
    )


def test_local_response_for_product_spectators_and_complex_marginals():
    from .cluster_study import local_terms
    from .local_response import environments, marginal

    n = 4
    t = 0.17
    state = reference(n, t)
    m = matrix(state)
    rho = m @ m
    left, right = environments(state)
    part = marginal(state, left, right, 1, 2)
    np.testing.assert_allclose(
        part, np.einsum("aibajb->ij", rho.reshape(2, 4, 2, 2, 4, 2)), atol=3e-13
    )
    space = make_space(state)
    seed = local_terms(n)(space, state, None, None)
    step = 1e-5
    derivative = (matrix(reference(n, t + step)) - matrix(reference(n, t - step))) / (
        2 * step
    )
    np.testing.assert_allclose(
        seed, space.encode(matrix_to_mpo(derivative, n, 16)), atol=4e-11
    )


def test_reused_transfers_match_general_complex_word_gram():
    from .word_gram import WordFit
    from .pump_signed import fit_jump_rotations

    rng = np.random.default_rng(424)
    n, m = 4, 5
    words = np.tile(np.eye(2, dtype=complex), (m, n, 1, 1))
    for j, w in enumerate(words):
        w[: j % 3] = Z
        w[j % n] = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    weight = np.array([1, 0, 0.1j, 0, -0.3])
    channels = [(weight, range(3)), (weight[[0, 2, 1, 4, 3]], range(1, 5))]
    x = reference(n, 0.2)
    np.testing.assert_allclose(
        WordFit(words, channels).coefficients(x),
        fit_jump_rotations(x, words, channels),
        rtol=1e-12,
        atol=1e-12,
    )


def test_compiled_jump_fit_equivalent_to_fermion_rails():
    from .word_gram import JumpFitSeed, fast_seed

    n = 4
    words = np.tile(I, (n, n, 1, 1))
    for j in range(n):
        words[j, :j] = Z
        words[j, j] = [[0.0, 0.0], [1.0, 0.0]]
    channels = []
    for j in range(n):
        for length in (1, 2):
            if j + length <= n:
                w = np.zeros(n)
                w[j : j + length] = 1.0
                channels.append((w, range(max(0, j - 1), min(n, j + length + 1))))
    # Real signed input: the optimized JW encoder uses a real coefficient matrix.
    from ..offcritical_siip.pump_test import dense_root

    x = matrix_to_mpo(dense_root(n, 0.23, 1.0), n, 16)
    space = make_space(x)
    np.testing.assert_allclose(
        JumpFitSeed(words, channels)(space, x, None, None),
        fast_seed(x, space, 1.0, 1),
        atol=2e-12,
    )


def test_sparse_compilation_for_site_dependent_words():
    from .word_gram import WordFit
    from .pump_signed import fit_jump_rotations

    rng = np.random.default_rng(954)
    words = rng.normal(size=(9, 4, 2, 2)) + 1j * rng.normal(size=(9, 4, 2, 2))
    weights = np.zeros(9)
    weights[0] = 1.0
    channels = [(weights, [0, 4, 6])]
    x = reference(4, 0.2)
    np.testing.assert_allclose(
        WordFit(words, channels).coefficients(x),
        fit_jump_rotations(x, words, channels),
        rtol=1e-12,
        atol=1e-12,
    )
    for invalid in ([1, 1], [1.5]):
        with pytest.raises(ValueError, match="neighborhood"):
            WordFit(words, [(weights, invalid)])


def test_generic_opening_normalizes_and_enforces_its_bond_cap():
    from .mpo import MPOModel
    from factor_tdvp.tangent_solver import tn

    initial = reference(4, 0)

    def open_channel(t, cap, work):
        return tn.scale(reference(4, t), 1.5), {"compression": 0.001}

    model = MPOModel(initial, generator(4), opening=open_channel)
    y, report = model.open(0.05, 2, 4)
    assert y.bond_dimension() <= 2 and tn.norm(y) == pytest.approx(1)
    assert report["compression"] > 0.001
