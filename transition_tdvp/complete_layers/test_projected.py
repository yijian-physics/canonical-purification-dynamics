"""Independent channel and vectorization checks for the S-II-P adapter."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm

from .common import channel, matrix
from .prep import convert
from .projected import paired, rotation, update

X = np.array([[0.0, 1.0], [1.0, 0.0]])
Y = np.array([[0.0, -1j], [1j, 0.0]])
Z = np.diag([1.0, -1.0])
H = np.kron(X, np.eye(2))
P = 0.25


def other():
    rng = np.random.default_rng(8301)
    q = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    return q @ np.kron(Z, np.eye(2)) @ q.conj().T


def embed(n, sites, F):
    order = tuple(sites) + tuple(j for j in range(n) if j not in sites)
    before = np.arange(2**n).reshape((2,) * n).transpose(order).reshape(-1)
    u = np.zeros((2**n, 2**n), complex)
    u[np.ix_(before, before)] = np.kron(F, np.eye(2 ** (n - len(sites))))
    return u


def root(x):
    d, v = np.linalg.eigh(x)
    return (v * np.sqrt(np.maximum(d, 0))) @ v.conj().T


def kraus(x, f):
    return (1 - P) * x + P * f @ x @ f.conj().T


def experiment():
    """Return largest discrepancy across seeded complex physical states."""
    rng = np.random.default_rng(11491)
    out = {}
    for name, f in (("matching", channel("B")), ("held", other()), ("antipodal", -H)):
        r = rotation(f)
        errors = []
        for _ in range(7):
            a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            x = a @ a.conj().T
            x /= np.trace(x)
            rotated = r @ kraus(r.conj().T @ x @ r, H) @ r.conj().T
            errors.append(np.linalg.norm(rotated - kraus(x, f)))
        out[name] = (float(np.linalg.norm(r @ H @ r.conj().T - f)), float(max(errors)))
    return out


class Adapter(unittest.TestCase):
    def test_basis(self):
        f = channel("B")
        supplied = expm((1j * np.pi / 24) * np.kron(Y, X))
        self.assertLess(np.linalg.norm(rotation(f) - supplied), 1e-12)
        for vals in experiment().values():
            self.assertLess(max(vals), 1e-12)
        for bad in (np.eye(4), np.diag([1.0, 1.0, 1.0, -1.0]), H + 0.5 * np.eye(4)):
            with self.assertRaises(ValueError):
                rotation(bad)

    def test_vectorization(self):
        r = rotation(other())
        a = np.arange(16).reshape(4, 4) + 1j * np.eye(4)

        def vector(x):
            return x.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).ravel()

        np.testing.assert_allclose(paired(r) @ vector(a), vector(r @ a @ r.conj().T), atol=2.0e-13)

    def test_oriented_paths(self):
        """Substitute an exact local-basis solver to isolate conjugation and routing."""
        rng = np.random.default_rng(3445)
        n = 4
        a = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        y = convert(root(rho), 1.0e-12)

        def solve(x, op, end, policy, seconds):
            self.assertFalse(policy.orbit)
            self.assertAlmostEqual(-np.expm1(-2 * end) / 2, P)
            self.assertEqual(len(op), 1)
            j, h = next(iter(op.items()))
            r = matrix(x)
            z = root(kraus(r @ r.conj().T, embed(n, [j], h)))
            meta = {
                "status": "complete",
                "attempts": [],
                "pre_cuts": [{"tails": [0.0], "shift": 0.0}],
                "details": [],
                "iterations": 1,
                "matvecs": 1,
                "solves": 1,
                "compression": 0.0,
                "max_res": 0.0,
                "work_rank": 16,
                "max_dim": 1,
                "max_rank": 16,
                "rank_retries": 0,
                "chosen_cap": 16,
                "force_cut": 0.0,
                "local_checks": [],
            }
            return [(0.0, x), (end, convert(z, 1.0e-12))], meta

        for sites in ((0,), (1, 2), (3, 0)):
            for f in (X,) if len(sites) == 1 else (channel("B"), other()):
                with patch(__package__ + ".projected.expose", side_effect=solve) as fake:
                    z, info = update(y, sites, f, P, scale=0.1)
                self.assertEqual(fake.call_count, 1)
                self.assertEqual(info["status"], "complete")
                t = root(kraus(rho, embed(n, sites, f)))
                self.assertLess(np.linalg.norm(matrix(z) - t), 1.0e-10)

    def test_midpoint(self):
        n = 6
        y = [np.diag([0.8, 0.6]).reshape(1, 4, 1) for _ in range(n)]
        x = matrix(y)
        for sites, f in [
            ((2,), X),
            ((2, 3), channel("B")),
            ((5, 0), channel("B")),
            ((5, 0), other()),
        ]:
            z, meta = update(y, sites, f, P)
            target = root(kraus(x @ x.conj().T, embed(n, sites, f)))
            self.assertEqual(meta["status"], "complete")
            self.assertGreater(meta["solves"], 0)
            self.assertLess(np.linalg.norm(matrix(z) - target), 0.01)
            self.assertGreaterEqual(meta["peak"], max(a.shape[-1] for a in z))


if __name__ == "__main__":
    print(experiment())
    unittest.main()
