"""Dense checks of the local lift, spatial truncation and root observers.

Run with python3 -Bm transition_tdvp.complete_layers.test_layers.
"""

import unittest
from functools import reduce

import numpy as np
from scipy.linalg import polar

from . import lift, score, spatial
from .common import channel, matrix
from .test_projected import embed


def random_array(rng, *shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def sample(rng, n, cap):
    """A complex purification with no real, parity or canonical gauge assumption."""
    ranks = [min(cap, 4 ** min(i, n - i)) for i in range(n + 1)]
    cores = [random_array(rng, ranks[i], 4, ranks[i + 1]) for i in range(n)]
    cores[0] /= np.linalg.norm(matrix(cores))
    return cores


def bits(n, sites):
    """Computational basis permutations, built from bit values only."""
    seq = tuple(sites) + tuple(i for i in range(n) if i not in sites)
    words = np.arange(2**n)
    return [(words >> (n - i - 1)) & 1 for i in seq]


def trace_out(rho, n, sites):
    code = sum(d << (n - i - 1) for i, d in enumerate(bits(n, sites)))
    pos = np.argsort(code)
    h = 2 ** len(sites)
    r = len(pos) // h
    return np.trace(rho[np.ix_(pos, pos)].reshape(h, r, h, r), axis1=1, axis2=3)


def paired_indices(n, sites):
    code = sum(
        (2 * d[:, None] + d[None, :]) << (2 * (n - i - 1)) for i, d in enumerate(bits(n, sites))
    )
    return np.argsort(code, axis=None).reshape(4 ** len(sites), -1)


def physical_root(rho):
    d, v = np.linalg.eigh(rho)
    return (v * np.sqrt(np.maximum(0, d))) @ v.conj().T


class Layers(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(539210)

    def test_marginal(self):
        # Open boundary panels, both exterior slicing directions and double layers.
        for cap in (5, 17):
            y = sample(self.rng, 8, cap)
            u = matrix(y)
            rho = u @ u.conj().T
            for start, w in ((1, 5), (6, 6), (4, 6), (7, 3), (5, 7)):
                sites = tuple((start + i) % 8 for i in range(w))
                with self.subTest(cap=cap, sites=sites):
                    actual = lift.marginal(y, sites)
                    self.assertLess(np.linalg.norm(actual - trace_out(rho, 8, sites)), 1e-12)
                    self.assertLess(abs(np.trace(actual) - 1), 1e-12)
            np.testing.assert_array_equal(matrix(y), u)

    def test_compact_polar(self):
        a, b = (random_array(self.rng, 64, 16) / 32 for _ in range(2))
        # Resolve the regularizer in a scaled test. At physical scale null-space
        # vectors of the full SVD are ill-conditioned, so compare the action on a.
        for scale in (1.0, 1e-5):
            act, meta = lift.train(scale * a, scale * b)
            eye = np.eye(64)
            full, _ = polar(scale**2 * (b @ a.conj().T) + 1e-12 * eye)
            gate = act(eye)
            self.assertLess(np.linalg.norm(gate.conj().T @ gate - eye), 1e-12)
            self.assertLess(np.linalg.norm((gate - full) @ a), 1e-11)
            self.assertAlmostEqual(meta["fit"], scale * np.linalg.norm(full @ a - b), places=12)
            if scale < 1:
                self.assertLess(np.linalg.norm(gate - full), 1e-11)
        act, _ = lift.train(a, a)
        self.assertLess(np.linalg.norm(act(a) - a), 1e-12)

    def test_prediction_and_replay(self):
        n = 8
        y = sample(self.rng, n, 6)
        x = matrix(y)
        rho = x @ x.conj().T
        for model, sites, w in (("A", (0,), 3), ("B", (7, 0), 4)):
            with self.subTest(model=model):
                jump = channel(model)
                f = embed(n, sites, jump)
                out = 0.75 * rho + 0.25 * f @ rho @ f.conj().T
                context = tuple((sites[0] - 2 + i) % n for i in range(w + 2))
                window = context[1:-1]
                k = paired_indices(w + 2, tuple(range(1, w + 1)))
                a, b = (physical_root(trace_out(r, n, context)).ravel()[k] for r in (rho, out))
                factors = []
                updated, meta = lift.update(y, sites, jump, 0.25, w, 1, 1e-12, record=factors)
                q, turn = factors
                gate = np.eye(4**w) + q @ turn @ q.conj().T
                h = gate.conj().T @ (b @ a.conj().T + 1e-12 * np.eye(4**w))
                self.assertLess(np.linalg.norm(h - h.conj().T), 1e-11)
                self.assertGreater(np.linalg.eigvalsh(h).min(), -1e-12)
                self.assertAlmostEqual(meta["fit"], np.linalg.norm(gate @ a - b), places=11)
                self.assertEqual((meta["left"], meta["query"]), (window[0], w + 2))
                idx = paired_indices(n, window)
                proposal = np.empty_like(x)
                proposal.flat[idx] = gate @ x.ravel()[idx]
                replay = score.applied(x, n, window[0], w, *factors)
                self.assertLess(np.linalg.norm(proposal - replay), 1e-12)
                self.assertLess(np.linalg.norm(matrix(updated) - proposal), 2e-11)
                self.assertAlmostEqual(np.linalg.norm(matrix(updated)), 1, places=12)
        with self.assertRaises(ValueError):
            lift.predict(y, (0,), channel("A"), 0.25, n - 2, 1)

    def test_ordered_routing(self):
        y = sample(self.rng, 6, 5)
        x = matrix(y)
        gate = np.linalg.qr(random_array(self.rng, 64, 64))[0]
        for sites in ((2, 3, 4), (4, 5, 0), (5, 0, 1)):
            with self.subTest(sites=sites):
                idx = paired_indices(6, sites)
                z, meta = spatial.apply_gate(y, sites, gate, 1e-12)
                self.assertEqual(meta["swaps"], 0 if sites[0] == 2 else 6)
                self.assertLess(
                    np.linalg.norm(matrix(z).ravel()[idx] - gate @ x.ravel()[idx]), 2e-11
                )
                back, _ = spatial.apply_gate(z, sites, gate.conj().T, 1e-12)
                self.assertLess(score.distance(y, back), 2e-11)
        np.testing.assert_array_equal(matrix(y), x)

    def test_truncation(self):
        # Only the last Schmidt value fits in the discarded-norm budget.
        y = [np.eye(4)[0].reshape(1, 4, 1) for _ in range(4)]
        weights = np.array([1.0, 0.05, 0.0006, 0.0004])
        weights /= np.linalg.norm(weights)
        v = np.diag(weights).ravel()
        d = np.eye(16)[0] - v
        gate = np.eye(16) - 2 * np.outer(d, d) / (d @ d)
        z, m = spatial.apply_gate(y, (1, 2), gate, 0.0007)
        self.assertEqual(z[1].shape[-1], 3)
        self.assertAlmostEqual(m["discard"], weights[-1] ** 2, places=14)
        self.assertAlmostEqual(m["normal"], np.linalg.norm(weights[:-1]) - 1, places=13)
        self.assertAlmostEqual(np.linalg.norm(matrix(z)), 1, places=13)
        self.assertAlmostEqual(m["movement"], np.hypot(weights[-1], m["normal"]), places=13)

    def test_swap_budget(self):
        y = sample(self.rng, 8, 17)
        gate = np.linalg.qr(random_array(self.rng, 64, 64))[0]
        sites = (7, 0, 1)
        idx = paired_indices(8, sites)
        tol = 0.15
        z, m = spatial.apply_gate(y, sites, gate, tol)
        self.assertGreater(m["swap_discard"], 0)
        self.assertLessEqual(m["swap_discard"], m["discard"])
        share = tol**2 / (m["swaps"] + len(sites) - 1)
        self.assertLessEqual(m["swap_discard"], m["swaps"] * share)
        self.assertLessEqual(m["discard"] - m["swap_discard"], (len(sites) - 1) * share)
        self.assertLessEqual(m["discard"], tol**2)
        self.assertAlmostEqual(np.linalg.norm(matrix(z)), 1, places=12)
        shift = np.linalg.norm(matrix(z).ravel()[idx] - gate @ matrix(y).ravel()[idx])
        self.assertLessEqual(shift, m["movement_bound"] + 1e-12)

    def test_observers(self):
        n = 7
        y, z = (sample(self.rng, n, cap) for cap in (4, 9))
        x = matrix(y)
        prob = (x @ x.conj().T).diagonal().real
        sign = np.array([1, -1])
        parity = prob @ reduce(np.kron, [sign] * n)
        local = [
            prob @ np.kron(np.ones(2**j), np.kron(sign, np.ones(2 ** (n - j - 1))))
            for j in range(n)
        ]
        for p, values, drift in (score.obs(y), score.dense_observables(x)):
            self.assertAlmostEqual(p, parity, places=12)
            np.testing.assert_allclose(values, local, rtol=0, atol=1e-12)
            self.assertAlmostEqual(drift, 0, places=12)
        self.assertAlmostEqual(score.distance(y, z), np.linalg.norm(x - matrix(z)), places=12)


if __name__ == "__main__":
    unittest.main()
