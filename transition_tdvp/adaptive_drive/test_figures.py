"""Recompute coordinates, eligibility, supporting diagnostics and table entries."""

import csv
import math
import unittest
from collections import defaultdict

from . import figures as f


def source(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


class Trace(f.Page):
    """Capture plotted positions and table cells before serialization to PDF."""

    def __init__(self, data):
        super().__init__(None, data)
        self.cells = defaultdict(list)
        self.artists = []
        self.stops = []
        self.lines = []
        self.bands = []

    def text(self, x, y, value, *args):
        self.cells[y].append(str(value))

    def marker(self, x, y, color, kind, r):
        if y > 130:
            self.artists.append((color, round(x, 6), round(y, 6)))

    def cross(self, x, y):
        if y > 130:
            self.stops.append((round(x, 6), y))

    def rect(self, x, y, w, h, color):
        if y > 130 and color == f.GOLD:
            self.bands.append((x + w / 2, y, h))

    def line(self, x, y, x2, y2, color=None, *args):
        if y > 130 and color == f.ALERT:
            self.lines.append((x, y, x2, y2))


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = source(f.DATA / "summary.csv")
        cls.traces = source(f.DATA / "events.csv")
        data = f.Tables(f.DATA)
        cls.a = Trace(data)
        cls.a.costs()
        cls.b = Trace(data)
        cls.b.trajectory()

    def eligible(self, c, m):
        group = [r for r in self.records if (r["case"], r["method"]) == (c, m)]
        for r in group:
            yes = r["stop"] == "complete" and float(r["guarded_peak"]) < 0.01
            self.assertEqual(yes, r["passed"] == "True")
            self.assertEqual(int(r["reps"]), 3 if yes else 1)
        return sorted((r for r in group if r["passed"] == "True"), key=lambda r: float(r["cpu"]))

    def test_cpu_and_error_axes(self):
        expected = []
        rejected = []
        cases = ("bweak", "bhalf", "dweak", "dhalf")
        self.assertEqual(len(self.records), 44)
        for r in self.records:
            case = r["case"]
            seconds = float(r["cpu"])
            x = (
                84
                + cases.index(case) * 275
                + 245 * math.log10(seconds / 0.021) / math.log10(2000 / 0.021)
            )
            if r["stop"] != "complete":
                rejected.append((round(x, 6), 501))
                continue
            pct = float(r["guarded_peak"]) * 100
            y = 202 + 261 * math.log10(150 / pct) / math.log10(150 / 0.03)
            method = r["method"]
            expected.append((f.LIFT if method == "lift" else f.SIIP, round(x, 6), round(y, 6)))
            passes = self.eligible(case, method)
            if passes and passes[0] == r:
                expected.append((f.TEAL, round(x, 6), round(y, 6)))
        self.assertCountEqual(expected, self.a.artists)
        self.assertCountEqual(rejected, self.a.stops)
        self.assertEqual(len(self.a.lines), 4)
        for x, y, x2, y2 in self.a.lines:
            self.assertEqual(x2 - x, 245)
            self.assertEqual(y, y2)
            self.assertAlmostEqual(y, 202 + 261 * math.log10(150) / math.log10(5000))

    def test_minimum_table(self):
        for i, c in enumerate(("bweak", "bhalf", "dweak", "dhalf")):
            cells = self.a.cells[648 + 32 * i]
            a = self.eligible(c, "lift")
            b = self.eligible(c, "siip")
            for winners, index in ((a, 2), (b, 5)):
                if not winners:
                    self.assertEqual(cells[index : index + 3], ["–"] * 3)
                    continue
                top = winners[0]
                if index == 2:
                    self.assertAlmostEqual(float(cells[index]), float(top["policy"][4:]) * 1e-6)
                else:
                    self.assertEqual(cells[index], top["policy"])
                self.assertEqual(cells[index + 1], f"{float(top['cpu']):.4g}")
                self.assertEqual(cells[index + 2], f"{float(top['guarded_peak']) * 100:.4g}%")
            self.assertEqual(
                cells[-1], f"{float(b[0]['cpu']) / float(a[0]['cpu']):.4g}×" if a and b else "–"
            )

    def test_all_event_pairs(self):
        name = self.eligible("dweak", "siip")[0]["policy"]
        old = source(f.ARCHIVE / "events.csv")
        expected = []
        for color, seq in [
            (f.OLD, [r for r in old if r["method"] == "lift"]),
            (f.LIFT, [r for r in self.traces if r["policy"] == "tail1500"]),
            (f.SIIP, [r for r in self.traces if r["policy"] == name]),
        ]:
            hist = [r for r in seq if r["case"] == "dweak"]
            self.assertEqual([int(r["event"]) for r in hist], list(range(-1, 30)))
            for r in hist:
                x = 116 + 33.8 * (1 + int(r["event"]))
                y = 187 + 163 * math.log10(22 / (100 * float(r["upper"]))) / math.log10(22 / 0.0008)
                h = 545 - 149 * (float(r["bond"]) / 560) ** 0.5
                for yi in (y, h):
                    expected.append((color, round(x, 6), round(yi, 6)))
        self.assertCountEqual(expected, self.b.artists)
        self.assertCountEqual(
            [
                (116 + 33.8 * (1 + k), y, h)
                for k in (6, 12, 18, 24)
                for y, h in ((187, 163), (396, 149))
            ],
            self.b.bands,
        )
        self.assertEqual(len(self.b.lines), 1)
        self.assertAlmostEqual(self.b.lines[0][1], 187 + 163 * math.log10(22) / math.log10(27500))

    def test_ladder(self):
        candidates = [r for r in self.records if r["case"] == "dweak" and r["method"] == "lift"]
        self.assertEqual(len(candidates), 7)
        for i, r in enumerate(sorted(candidates, key=lambda r: int(r["policy"][4:]))):
            row = self.b.cells[678 + 25 * i][:6]
            self.assertAlmostEqual(float(row[0]), float(r["policy"][4:]) * 1e-6)
            self.assertEqual(row[1:3], [f"{float(r[k]):.4g}" for k in ("cpu", "wall")])
            self.assertEqual(row[3], r["peak_bond"])
            self.assertEqual(row[4], f"{100 * float(r['guarded_peak']):.4g}%")
            self.assertEqual(
                row[5],
                "Pass" if r["passed"] == "True" else "Miss" if r["stop"] == "complete" else "Stop",
            )

    def test_support_and_rank_diagnostics(self):
        floors = source(f.DATA / "floors.csv")
        for c in ("bhalf", "dhalf"):
            values = [float(x["lower"]) for x in floors if x["case"] == c and x["event"] == "3"]
            self.assertEqual(len(values), 4)
            self.assertGreater(min(values), 0.02 + 0.0121)
            self.assertIn(f"{100 * min(values):.2f}%", self.a.cells[804][0])
        tails = source(f.ARCHIVE / "tails.csv")
        key = next(r for r in tails if (r["case"], r["event"], r["cut"]) == ("dweak", "12", "3"))
        self.assertIn(key["rank_1pct"], self.b.cells[788][-1])
        self.assertIn(f"{float(key['tail32']) * 100:.4g}%", self.b.cells[810][-1])
