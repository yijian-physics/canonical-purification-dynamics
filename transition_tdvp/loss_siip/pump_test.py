"""Dense, independent checks of the physical one-site S-II-P contractions."""
import numpy as np
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo

from ..compact_siip.pump import pump_source
from ..pump_scaling.kernels import round_root, sylvester_action
from .pump import OneSpace, one_source, Pump
from .integrate import Controls, evolve


def test_one_site_against_dense():
    rng = np.random.default_rng(31)
    n = 4
    a = rng.normal(size=(16, 16)) + 1j*rng.normal(size=(16, 16))
    # Deliberately truncated, nontrivial Hermitian tangent, complex state.
    x, _ = round_root(matrix_to_mpo(a @ a.conj().T, n, 16), 6)
    space = OneSpace(x)
    dx = rng.normal(size=space.dimension)
    v = matrix(space.decode(dx))
    m = matrix(x)
    expected = space.encode(matrix_to_mpo(m @ v + v @ m, n))
    np.testing.assert_allclose(sylvester_action(space, x)(dx), expected, atol=2e-12)
    rho = m @ m
    words = []
    for site in range(n):
        op = np.ones((1, 1))
        for j in range(n):
            local = np.diag([1., -1.]) if j < site else np.eye(2)
            if j == site:
                local = np.array([[0., 0.], [1., 0.]])
            op = np.kron(op, local)
        words.append(op)
    drho = np.zeros_like(m)
    for a, b in zip(words[:-1], words[1:]):
        op = a+b
        loss = op.T @ op
        drho += op @ rho @ op.T - .5*(loss @ rho + rho @ loss)
    np.testing.assert_allclose(
        one_source(x, space, pump_source(n, 0.).cores),
        space.encode(matrix_to_mpo(drho, n)), atol=2e-12
    )


def test_matched_full_one_and_two_site_runs():
    states = []
    for width in (1, 2):
        model = Pump(n=4, width=width, cap=16, start=1.)
        path, stats = evolve(model, [1., 1.125], Controls(16, 48, 1e-9))
        assert stats['forces'] == 3
        states.append(matrix(path[-1][1]))
    np.testing.assert_allclose(*states, atol=1e-9)
