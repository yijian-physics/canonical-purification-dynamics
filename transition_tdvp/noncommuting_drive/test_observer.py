"""Fast checks for entropy partitions, supported channels and observer guards."""

import unittest

import numpy as np

from .observer import (
    LOSS_RADIUS,
    ROOT_RADIUS,
    WIDTHS,
    Observer,
    _pulse,
    _spectrum,
    channel_check,
)
from .protocol import gate


class ObserverTests(unittest.TestCase):
    def setUp(self):
        self.r = Observer(9, 0.0, np.log(2))

    def test_channel_commutator(self):
        for v in (0.0, 0.5):
            np.testing.assert_allclose(gate(v), _pulse(v), atol=1.0e-14, rtol=0)
            for p in (2e-6, 0.4, 0.5):
                self.assertGreater(channel_check(v, p), p)

    def test_invalid_spin_support(self):
        with self.assertRaisesRegex(ValueError, "parity"):
            self.r.kick(0, np.kron(np.array([[0, 1], [1, 0]]), np.eye(4)))
        with self.assertRaises(ValueError):
            self.r.kick(8, gate(0.5))
        with self.assertRaises(ValueError):
            self.r.bath(8, 0.5)
        with self.assertRaises(ValueError):
            self.r.kick(2, 0.99 * gate(0.5))

    def test_spectrum_guards(self):
        for a in (np.diag([1.01, -0.01]), np.eye(2), np.array([[0.5, 0.01], [0, 0.5]])):
            with self.assertRaises(ArithmeticError):
                _spectrum(a)
        y, _, diagnostics = _spectrum(np.diag([0.25, 0.75]))
        np.testing.assert_allclose(y, np.diag([0.5, np.sqrt(0.75)]))
        self.assertLess(diagnostics["root_residual"], 1e-12)

    def test_identity_and_weak_bath(self):
        r = self.r
        a = r.rho.copy()
        out = r.bath(0, 0.0)
        np.testing.assert_array_equal(a, r.rho)
        self.assertEqual(out["change"], 0.0)
        for w in WIDTHS:
            self.assertAlmostEqual(out[f"L{w}"], 0.0, delta=LOSS_RADIUS)
        p = 2.0e-6
        h = -p * np.log(p) - (1 - p) * np.log1p(-p)
        for j in r.js:
            weak = r.bath(j, p)
            self.assertGreater(weak["change"], 0.0)
            for w in WIDTHS:
                self.assertLess(weak[f"L{w}"] + weak[f"e{w}"], h)
                self.assertLess(weak[f"identity_gap{w}"], LOSS_RADIUS)

    def test_stationary_sweep_and_reactivation(self):
        r = self.r
        for j in r.js:
            r.bath(j, 0.5)
        for j in r.js:
            self.assertLess(r.bath(j, 0.5)["change"], 1e-13)
        out = r.kick(2, gate(0.0))
        self.assertEqual(out["partition_j"], 3)
        self.assertLess(abs(out["entropy_gain"]), LOSS_RADIUS)
        self.assertLess(out["root_covariance"], ROOT_RADIUS)
        self.assertGreater(max(abs(out[f"L{w}"]) for w in WIDTHS), 1e-5)
        changes = [r.bath(j, 0.5)["change"] for j in r.js]
        self.assertGreater(max(changes), 1e-5)


if __name__ == "__main__":
    unittest.main()
