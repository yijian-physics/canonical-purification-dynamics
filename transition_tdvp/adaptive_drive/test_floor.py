"""Independent small Procrustes solves and scratch-free checks of the offline diagnostic."""

import csv
import unittest

import numpy as np

from ..multilayer_scaling.config import read
from ..noncommuting_drive.reference import path
from .floor import CASES, FILE, GOAL, RADIUS, optimum, unfold


class FloorTest(unittest.TestCase):
    def test_dense_procrustes(self):
        rng = np.random.default_rng(43)

        def sample(n, m):
            x = rng.normal(size=(n, m)) + 1j * rng.normal(size=(n, m))
            return x / np.linalg.norm(x)

        for n, m in ((16, 4), (4, 16), (8, 8)):
            x, y = sample(n, m), sample(n, m)
            q = np.linalg.qr(sample(n, n))[0]
            for a, b in ((x, y), (q @ x, x), (x[:, :1] @ x[0:1, :], y)):
                u, s, vh = np.linalg.svd(b @ a.conj().T)
                d, overlap, gap = optimum(a, b)
                self.assertAlmostEqual(overlap, s.sum(), places=12)
                self.assertAlmostEqual(d, np.linalg.norm((u @ vh) @ a - b), places=12)
                self.assertLess(gap, 1e-12)
            self.assertLess(optimum(q @ x, x)[0], 1e-12)

    def test_window_coordinates(self):
        # In four spins flip the ket of spin 1 and the bra of spin 2.
        rng = np.random.default_rng(54)
        x = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
        y = x[np.arange(16) ^ 4, :][:, np.arange(16) ^ 2]
        target = unfold(x, 1, 2)[np.arange(16) ^ 9]
        np.testing.assert_array_equal(unfold(y, 1, 2), target)

    def test_archive(self):
        with FILE.open(newline="") as f:
            rows = list(csv.DictReader(f))
        labels = [(r["case"], int(r["event"]), int(r["left"])) for r in rows]
        expected = [
            (c, i, l) for c in CASES for i, s in [(2, [0, 1, 2]), (3, [1, 2, 3, 4])] for l in s
        ]
        self.assertEqual(labels, expected)
        for row, (case, i, l) in zip(rows, labels):
            ref = read(path(case))["rows"]
            self.assertEqual(row["before_sha256"], ref[i - 2]["root_sha256"])
            self.assertEqual(row["after_sha256"], ref[i - 1]["root_sha256"])
            self.assertEqual(int(row["j"]), ref[i - 1]["j"])
            self.assertEqual(int(row["width"]), 6)
            d, overlap = float(row["floor"]), float(row["overlap"])
            self.assertTrue(0 <= d <= 2)
            self.assertAlmostEqual(d * d, 2 - 2 * overlap, delta=1e-10)
            self.assertLess(float(row["sq_identity_gap"]), 1e-10)
            self.assertEqual(float(row["lower"]), max(0.0, d - RADIUS))
            self.assertEqual(float(row["upper"]), d + RADIUS)
            self.assertEqual(float(row["min_displacement"]), max(0.0, d - RADIUS - 2 * GOAL))
