"""Cross-check the first-sweep observer without loading or timing a solver."""

import csv
import gzip
import itertools
import unittest
from pathlib import Path

import numpy as np

from ..adaptive_drive.floor import optimum, unfold
from ..dynamical_markov.reference import TC, physical
from ..dynamical_markov.spatial_reference import prefix_root
from ..multilayer_scaling.driven_test import (
    conditional_information,
    full_map,
    full_spectrum,
)
from . import dimer as testbed


def _gram(cores):
    """Independent double-layer contraction of the full window Gram on its cut indices."""
    g = np.ones((1, 1))
    for c in cores:
        g = np.einsum("ab,aqr,bqs->rs", g, c.conj(), c)
    return g


def _factor(x):
    e, v = np.linalg.eigh((x + x.conj().T) / 2)
    # The after-map w=3 interior Gram has eight null modes by flip
    # invariance. Suppress roundoff on that null space only in this check.
    assert min(e) > -1e-13 and np.all((e < 1e-13) | (e > 1e-6))
    return np.sqrt(np.where(e < 1e-13, 0.0, e))[:, None] * v.conj().T


def _uncompressed_trace(cores, left, w):
    """Recontract the literal prefix MPO, including the entire exterior."""
    right = left + w
    gram = np.kron(_gram(cores[:left]), _gram([c.transpose(2, 1, 0) for c in cores[right:][::-1]]))
    size = cores[left].shape[0]
    eye = np.eye(size)
    x = np.einsum("ia,jb->ijab", eye, eye)
    for c in cores[left:right]:
        x = np.einsum("ijab,aqr,bqs->ijrs", x, c.conj(), c)
    g = x.transpose(0, 2, 1, 3).reshape(gram.shape)
    z = _factor(g) @ _factor(gram).T
    return z / np.linalg.norm(z)


class DimerTest(unittest.TestCase):
    def test_physical_svd(self):
        n = 7
        initial = physical(n, 0.0, TC)
        x0, h0 = full_spectrum(initial)
        for p in testbed.PROBS:
            rho, x, h = initial, x0, h0
            for j in range(0, n - 2, 2):
                sigma = full_map(rho, n, j, p)
                y, k = full_spectrum(sigma)
                c0, c1 = (
                    conditional_information(rho, h, n, j),
                    conditional_information(sigma, k, n, j),
                )
                metrics = testbed.metrics(n, j, p)
                for w in (4, 6):
                    self.assertLess(abs(c0[w] - c1[w] - metrics[f"loss{w}"]), testbed.LOSS_RADIUS)
                self.assertLess(
                    abs(np.linalg.norm(y - x0) - metrics["omit"]), 2 * testbed.ROOT_RADIUS
                )
                for row in testbed.windows(n, j, p):
                    i, w = row["left"], row["width"]
                    a, b = unfold(x, i, w), unfold(y, i, w)
                    if w <= 4:
                        # Direct dense SVD of the cross matrix in physical coordinates.
                        u, _, vh = np.linalg.svd(b @ a.conj().T)
                        d = np.linalg.norm(u @ vh @ a - b)
                    else:
                        d, _, _ = optimum(a, b)
                    self.assertLess(abs(d - row["d"]), testbed.RADIUS)
                rho, x, h = sigma, y, k

    def test_legacy_archive(self):
        path = Path(__file__).resolve().parents[1] / "adaptive_drive/data/floors.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for p, case in zip(testbed.PROBS, ("bweak", "bhalf")):
            for j in (2, 4):
                legacy = {
                    int(r["left"]): float(r["floor"])
                    for r in rows
                    if r["case"] == case and int(r["j"]) == j
                }
                self.assertGreater(len(legacy), 0)
                for r in testbed.windows(11, j, p):
                    if r["width"] == 6:
                        self.assertLess(abs(r["d"] - legacy[r["left"]]), testbed.RADIUS)

    def test_long_chain(self):
        # Compare squared distances well away from exact zero. The explicit
        # double layers are less stable than the QR construction near rank loss.
        n, j = 99, 48
        x, y = [prefix_root(n, TC, j // 2 + i) for i in (0, 1)]
        for w in (3, 6, 9, 10, 13, 15, 22, 24, 28):
            for left in range(j - int(w > 3), j + 1):
                a, b = (_uncompressed_trace(s, left, w) for s in (x, y))
                d, gap = testbed.window(0.5, j + 1 - left, left + w - (j + 2), False, False)
                sq = 2 - 2 * np.linalg.svd(b @ a.conj().T, compute_uv=False).sum()
                self.assertLess(abs(d * d - sq), 1e-12)
                self.assertLess(gap, 1e-12)

    def test_all_windows(self):
        maxima = {}
        with (
            (testbed.DATA / "dimer.csv").open() as f,
            gzip.open(testbed.DATA / "dimer_windows.csv.gz", "rt") as g,
        ):
            records = csv.DictReader(f)
            data = csv.DictReader(g)
            for p, n in itertools.product(testbed.PROBS, testbed.SIZES):
                peak = {k: 0 for k, tol in testbed.goals(n)}
                for j in range(0, n - 2, 2):
                    by_width = {}
                    for w in range(3, n + 1):
                        options = {}
                        for i in range(max(0, j + 3 - w), min(j, n - w) + 1):
                            r = next(data)
                            self.assertEqual(
                                (
                                    float(r["p"]),
                                    int(r["n"]),
                                    int(r["j"]),
                                    int(r["event"]),
                                    int(r["width"]),
                                    int(r["left"]),
                                ),
                                (p, n, j, j // 2 + 1, w, i),
                            )
                            options[i] = float(r["d"])
                            self.assertLess(float(r["sq_identity_gap"]), 1e-12)
                            for start in (i, i + 1):
                                if start in by_width.get(w - 1, {}):
                                    self.assertLess(
                                        options[i], by_width[w - 1][start] + testbed.RADIUS
                                    )
                        by_width[w] = options
                    expected = testbed.metrics(n, j, p)
                    for k, tol in testbed.goals(n):
                        row = next(records)
                        self.assertEqual(
                            (float(row["p"]), int(row["n"]), int(row["j"]), row["goal"]),
                            (p, n, j, k),
                        )
                        self.assertEqual(float(row["tol"]), tol)
                        self.assertEqual(int(row["edge"]), int(j in (0, n - 3)))
                        width = int(row["width"])
                        for key, value in expected.items():
                            self.assertLess(abs(value - float(row[key])), testbed.RADIUS)
                        self.assertEqual(width, int(row["w_min"]))
                        self.assertEqual(width, int(row["w_max"]))
                        peak[k] = max(peak[k], width)
                        if width > 3:
                            self.assertGreater(
                                min(by_width[width - 1].values()) - testbed.RADIUS, tol
                            )
                        options = by_width[width]
                        d = min(options.values())
                        self.assertEqual(float(row["d"]), d)
                        self.assertEqual(options[int(row["left"])], d)
                        self.assertLess(d + testbed.RADIUS, tol)
                        self.assertEqual(
                            [int(i) for i in row["positions"].split()],
                            [i for i, x in options.items() if x <= d + 2 * testbed.RADIUS],
                        )
                maxima[p, n] = list(peak.values())
            self.assertIsNone(next(data, None))
            self.assertIsNone(next(records, None))
        for n in testbed.SIZES:
            self.assertEqual(maxima[2e-6, n], [3] * 6)
        self.assertEqual(
            [maxima[0.5, n][0] for n in testbed.SIZES], [5, 7, 7, 9, 10, 10, 10, 10, 10, 10]
        )
        self.assertEqual(maxima[0.5, 99], [10, 13, 15, 21, 23, 24])


if __name__ == "__main__":
    unittest.main()
