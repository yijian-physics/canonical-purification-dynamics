"""Independent physical controls for arXiv:2605.29113, Eqs. (1)–(3)."""
import unittest
import numpy as np
from scipy.linalg import expm

from transition_tdvp.swssb import (ABSORB, SCRAMBLE, _apply_local_update, make_swssb,
                    stationary_populations, swssb_generator, swssb_observables)


class TestSWSSB(unittest.TestCase):
    def test_local_rates_and_periodic_boundary(self):
        # At alpha=0, a single error at site 0 moves to site n-1 at rate 1.
        n = 5
        single = 1 << (n - 1)
        q = swssb_generator(n, 0).toarray()
        expected = np.zeros(2**n)
        expected[[single, 1]] = [-1, 1]
        np.testing.assert_allclose(q[:, single], expected)
        self.assertEqual(q[0, single | 1], 1.)
        snake = swssb_generator(n, 1).toarray()
        self.assertAlmostEqual(snake[0, 0], 0.)
        self.assertAlmostEqual(snake[single | 3, single], .25)
        for matrix in (q, snake):
            np.testing.assert_allclose(matrix.sum(axis=0), 0, atol=1e-13)
            r, c = np.where(matrix > 0)
            self.assertTrue(all(bin(a ^ b).count("1") % 2 == 0 for a, b in zip(r, c)))

    def test_local_channels_and_sparse_population_action(self):
        n = 4
        alpha = .44
        m = make_swssb(n, alpha)
        rho = m.initial_density
        independent = -n * rho
        for j in range(n):
            pair = [(j - 1) % n, j]
            independent += (1-alpha) * _apply_local_update(rho, n, pair, ABSORB)
            independent += alpha * _apply_local_update(rho, n, pair + [(j+1) % n], SCRAMBLE)
        np.testing.assert_allclose(m.rhs(rho), independent, atol=1e-14)
        g = np.random.default_rng(13)
        a = g.normal(size=rho.shape) + 1j*g.normal(size=rho.shape)
        hermitian = a + a.conj().T
        drho = m.rhs(hermitian)
        np.testing.assert_allclose(drho, drho.conj().T)
        np.testing.assert_allclose(np.trace(drho), 0, atol=1e-13)
        np.testing.assert_allclose(m.reference(.2), np.diag(expm(.2*m.generator.toarray()) @ m.initial))

    def test_mpo_including_wrap_and_coherences(self):
        from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
        rng = np.random.default_rng(21)
        for n in (3, 4, 5):
            source = rng.normal(size=(2**n, 2**n)) + 1j*rng.normal(size=(2**n, 2**n))
            rho = source + source.conj().T
            for alpha in (0., .44, 1.):
                model = make_swssb(n, alpha)
                result = matrix(model.mpo_rhs(matrix_to_mpo(rho, n)))
                np.testing.assert_allclose(result, model.rhs(rho), atol=2e-12, rtol=1e-12)

    def test_stationarity_including_short_orbits(self):
        for n in (3, 4, 6, 8):
            for alpha in (0., .15, .44, .8, 1.):
                m = make_swssb(n, alpha)
                self.assertAlmostEqual(m.stationary.sum(), 1.)
                np.testing.assert_allclose(m.generator @ m.stationary, 0., atol=1e-13)
                self.assertAlmostEqual(m.observables(m.stationary_density)["even_weight"], 0.)
                self.assertGreater(np.linalg.norm(m.rhs(m.initial_density)), 0.)

    def test_common_preparation_input_and_reference(self):
        from transition_tdvp.swssb_relaxation import UniformOddStart
        uniform = stationary_populations(6, 1.)
        for alpha in (.15, .44, .8):
            model = UniformOddStart(6, alpha)
            np.testing.assert_equal(model.reference(0.), np.diag(uniform))
            start = np.linalg.norm(uniform - model.stationary, 1)
            end = np.linalg.norm(model.reference(8.).diagonal() - model.stationary, 1)
            self.assertLess(end, .003 * start)

    def test_exact_endpoint_cmi_and_fidelity(self):
        n = 6
        absorbing = swssb_observables(stationary_populations(n, 0.), n)
        self.assertAlmostEqual(absorbing['defect_density'], 1/n)
        self.assertAlmostEqual(absorbing['fidelity'], 2/n)
        active = swssb_observables(stationary_populations(n, 1.), n)
        self.assertAlmostEqual(active['fidelity'], 1.)
        self.assertAlmostEqual(active['defect_density'], .5)
        np.testing.assert_allclose(list(active['cmi'].values()), np.log(2.))


if __name__ == "__main__":
    unittest.main()
