"""Small live checks and complete archived support checks without scratch roots."""

import itertools
import json
import unittest

import numpy as np

from ..multilayer_scaling.driven import matrix
from ..noncommuting_drive.observer import Observer as Physical
from .design import DATA, SIZES, T, design
from .large import LOSS_RADIUS, ROOT_RADIUS, WIDTHS, Observer, gate
from .large_support import RADIUS, report, scan
from .windows import read, starts


class Large(unittest.TestCase):
    def test_physical(self):
        # Pulse with active groups on both sides in a full physical overlap case.
        obs = Observer(9)
        exact = Physical(9, 0.0, T)
        for j, p in [(0, 0.5), (6, 2e-6), (2, None), (4, 0.5)]:
            a, b = (x.bath(j, p) if p is not None else x.kick(j, gate(0)) for x in (obs, exact))
            for w in WIDTHS:
                self.assertLess(abs(a[f"L{w}"] - b[f"L{w}"]), LOSS_RADIUS)
            gap = matrix(obs.root)
            gap[exact.ix] -= exact.root
            self.assertLess(np.linalg.norm(gap), ROOT_RADIUS)

    def test_signed(self):
        obs = Observer(9)
        self.assertAlmostEqual(obs.score([-obs.root[0], *obs.root[1:]])[0], 2.0, places=11)
        with self.assertRaises(ValueError):
            obs.kick(0, gate(0.5))

    def test_mpo_floor(self):
        obs = Observer(7)
        obs.bath(0, 0.5)
        x = obs.root
        obs.bath(2, 0.5)
        y = obs.root
        d = next(scan(x, y, 2))["floor"]

        def unfold(z):
            q = matrix(z).reshape((2,) * 14)
            rows = (2, 3, 4, 9, 10, 11)
            return q.transpose(rows + tuple(i for i in range(14) if i not in rows)).reshape(64, -1)

        s = np.linalg.svd(unfold(y) @ unfold(x).conj().T, compute_uv=False)
        self.assertAlmostEqual(d, float(np.sqrt(2 * (1 - s.sum()))), places=8)

    def test_overlap(self):
        full = json.loads((DATA / "large_checks.json").read_text())
        self.assertEqual({r["case"] for r in full}, {"9bweak", "9bhalf", "11bweak", "11bhalf"})
        for r in full:
            self.assertEqual(r["events"], len(design(r["case"], 5)[3]))
            self.assertLess(max(r["max_abs"].values()), ROOT_RADIUS)
            for op in ("bath", "kick"):
                self.assertLess(r["max_abs"][op], LOSS_RADIUS)
        support = json.loads((DATA / "large_support_checks.json").read_text())
        self.assertEqual(support["windows"], 340)
        self.assertLess(support["max_abs"], RADIUS)
        weak = json.loads((DATA / "large_weak_checks.json").read_text())
        self.assertEqual(len(weak), 4)
        for r in weak:
            self.assertLess(abs(r["direct"] - r["transfer"]), 1e-9)

    def test_tables(self):
        for weak in (False, True):
            tag = "large_weak" if weak else "large_support"
            raw = read(DATA / (tag + (".csv" if weak else ".csv.gz")))
            minima = iter(read(DATA / (tag + "_min.csv")))
            observed = set()
            for (n, i), group in itertools.groupby(
                raw, lambda row: (int(row["n"]), int(row["event"]))
            ):
                rows = []
                observed.add((n, i))
                for row in group:
                    if not rows:
                        j = int(row["j"])
                    self.assertEqual((int(row["k"]) - 1) % (n // 2), int(row["j"]) // 2)
                    self.assertEqual(int(row["event"]), int(row["k"]) + int(row["layer"]) - 1)
                    rec = {k: float(row[k]) for k in ("floor", "lower", "upper")}
                    rec.update({k: int(row[k]) for k in ("width", "left")})
                    if row["method"] == "identity_bound":
                        self.assertLessEqual(float(row["identity_distance"]), 1e-7)
                    if row["method"] == "svd":
                        self.assertLess(float(row["sq_identity_gap"]), 1e-10)
                    self.assertTrue(0 <= rec["lower"] <= rec["floor"] <= rec["upper"])
                    rows.append(rec)
                end = rows[-1]["width"] if weak else n
                self.assertEqual(
                    [(r["width"], r["left"]) for r in rows],
                    [(w, l) for w in range(3, end + 1) for l in starts(n, j, w)],
                )
                for r in report(rows, n, j):
                    entry = next(minima)
                    self.assertEqual((n, i), (int(entry["n"]), int(entry["event"])))
                    for key, value in r.items():
                        self.assertEqual(str(value), entry[key])
            self.assertIsNone(next(minima, None))
            expected = {
                (n, e["event"])
                for n in SIZES[2 if weak else 1 :]
                for e in design(f"{n}bweak", 5)[3]
                if e["op"] == "bath" and e["layer"] >= 2
            }
            self.assertEqual(observed, expected)
