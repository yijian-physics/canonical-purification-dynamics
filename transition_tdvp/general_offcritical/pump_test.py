"""Dense checks of the reference-free window seeds and full pump source."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, mpo
from ..offcritical_siip.pump_test import dense_rhs
from ..pump_scaling.kernels import make_space
from ..offcritical_siip.pump import projected_rhs
from .pump import pump_generator
from .pump_window import local_seed, rotation_seed, marginals
from .mpo import GeneratorSource


def random_positive(n):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
    x = np.eye(2**n) + a @ a.conj().T
    return matrix_to_mpo(x / np.linalg.norm(x), n, 4 ** (n // 2))


@pytest.mark.parametrize("seed", [local_seed, rotation_seed])
def test_complete_two_site_seed_matches_dense_sylvester(seed):
    x = random_positive(2)
    space = make_space(x)
    generator = pump_generator(2, 1.0)
    f = matrix(space.decode(seed(x, space, generator)))
    root = matrix(x)
    np.testing.assert_allclose(
        root @ f + f @ root, dense_rhs(2, 1.0, root @ root), atol=2e-12
    )


def test_window_marginals_and_direct_projected_source():
    n = 4
    x = random_positive(n)
    space = make_space(x)
    generator = pump_generator(n, 1.0)
    rho = mpo.multiply(x, x)
    dot = dense_rhs(n, 1.0, matrix(rho))
    full = dot.reshape((2,) * (2 * n))
    singles, pairs = marginals(rho, generator)
    for j, a in enumerate(singles):
        sites = [j] + [i for i in range(n) if i != j]
        local = (
            full.transpose(sites + [i + n for i in sites])
            .reshape(2, 8, 2, 8)
            .trace(axis1=1, axis2=3)
        )
        np.testing.assert_allclose(a, local, atol=2e-12)
    for j, a in enumerate(pairs):
        sites = [j, j + 1] + [i for i in range(n) if i not in (j, j + 1)]
        local = (
            full.transpose(sites + [i + n for i in sites])
            .reshape(4, 4, 4, 4)
            .trace(axis1=1, axis2=3)
        )
        np.testing.assert_allclose(a, local, atol=2e-12)
    np.testing.assert_allclose(
        GeneratorSource(generator)(x, space), projected_rhs(x, space, 1.0), atol=2e-12
    )


def test_modular_jump_lift_on_noncommuting_local_states():
    from .pump_modular import lift

    rng = np.random.default_rng(12)
    for n in (2, 3):
        root = matrix(random_positive(n))
        rho = root @ root
        jump = rng.normal(size=rho.shape) + 1j * rng.normal(size=rho.shape)
        z, a = lift(rho, jump)
        raw = jump @ root @ z.conj().T - jump.conj().T @ root @ z
        force = (raw + raw.conj().T) / 4 + a @ root - root @ a
        loss = jump.conj().T @ jump
        target = jump @ rho @ jump.conj().T - (loss @ rho + rho @ loss) / 2
        np.testing.assert_allclose(a + a.conj().T, 0, atol=2e-12)
        np.testing.assert_allclose(root @ force + force @ root, target, atol=2e-11)


def test_signed_jump_regression_minimizes_global_residual_with_fermion_prefix():
    from .pump_signed import fit_modular, signed_window
    from .pump_jump_seed import local_jumps
    from .local_response import environments

    n = 4
    x = random_positive(n)
    left, right = environments(x)
    odd = [np.ones((1, 1))]
    for core in x.tensors:
        odd.append(
            sum(
                s * core[:, q].conj().T @ odd[-1] @ core[:, q]
                for q, s in enumerate((1.0, -1.0, -1.0, 1.0))
            )
        )
    local = local_jumps(2)[0]
    gram, (cross,) = signed_window(x, left, right, odd, 1, 2, [local])
    z, _ = fit_modular(gram, cross)

    def embed(v):
        return np.kron(np.kron(np.diag([1.0, -1.0]), v), np.eye(2))

    root = matrix(x)
    columns = np.stack(
        [(root @ embed(a)).ravel() for a in np.eye(16).reshape(16, 4, 4)], axis=1
    )
    rhs = (embed(local) @ root).ravel()
    exact = np.linalg.lstsq(columns, rhs, rcond=None)[0].reshape(4, 4)
    np.testing.assert_allclose(z, exact, atol=2e-12)


def test_generic_word_rotation_agrees_with_fermionic_rail_and_full_matrix():
    from .pump_signed import fit_jump_rotations, encode_word_rotation, word_seed
    from .pump_jump_seed import local_jumps

    n = 3
    x = random_positive(n)
    space = make_space(x)
    words = np.tile(np.eye(2), (n, n, 1, 1))
    for j in range(n):
        words[j, :j] = np.diag([1.0, -1.0])
        words[j, j] = np.array([[0.0, 0.0], [1.0, 0.0]])
    sources = [
        (weights, np.arange(n))
        for weights in list(np.eye(n)) + list(np.eye(n)[:-1] + np.eye(n)[1:])
    ]
    coeff = fit_jump_rotations(x, words, sources)
    J = local_jumps(n)
    root = matrix(x)
    zcols = np.array([(root @ a).ravel() for a in J]).T
    acc = np.zeros_like(root)
    for weights, _ in sources:
        jump = sum(k * a for k, a in zip(weights, J))
        z = sum(
            k * a
            for k, a in zip(
                np.linalg.lstsq(zcols, (jump @ root).ravel(), rcond=None)[0], J
            )
        )
        raw = jump @ root @ z.conj().T - jump.conj().T @ root @ z
        acc += (raw + raw.conj().T) / 4
    actual = matrix(space.decode(encode_word_rotation(x, space, words, coeff)))
    np.testing.assert_allclose(actual, acc, atol=2e-12)
    x_real = matrix_to_mpo(root.real, 3, 4)
    space = make_space(x_real)
    coeff = fit_jump_rotations(x_real, words, sources)
    generic = encode_word_rotation(x_real, space, words, coeff)
    np.testing.assert_allclose(word_seed(x_real, space, 1.0, n), generic, atol=2e-12)
