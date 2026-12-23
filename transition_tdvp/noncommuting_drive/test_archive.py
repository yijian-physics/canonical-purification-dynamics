"""Independently reduce the original CSVs by bath counter, including interlayer rotations."""

import csv
import unittest

from .archive import ACC, CONTROLS, rows


class ArchiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = rows()

    def test_layers(self):
        self.assertEqual(len(self.data), 60)
        self.assertEqual(
            {(r["case"], r["layer"], r["width"]) for r in self.data},
            {(c, l, w) for c in CONTROLS for l in range(1, 6) for w in (4, 6)},
        )
        with (ACC / "per_map.csv").open(newline="") as stream:
            local = [
                r
                for r in csv.DictReader(stream)
                if r["run"] in CONTROLS and r["tag"] == "main" and r["method"] == "local"
            ]
        with (ACC / "economy_events.csv").open(newline="") as stream:
            seed = [
                r for r in csv.DictReader(stream) if r["parent"] in CONTROLS and r["tag"] == "seed"
            ]
        for row in self.data:
            c, end, w = row["case"], row["layer"] * 5, row["width"]
            x, e = f"L{w}", f"e{w}"
            lift = [r for r in local if r["run"] == c and int(r["k"]) <= end]
            siip = [r for r in seed if r["parent"] == c and int(r["k"]) <= end]
            maps = [r for r in lift if r["op"] == "xx" and int(r["k"]) > end - 5]
            self.assertEqual(len(maps), 5)
            self.assertEqual(row["maximum"], max(float(r[x]) for r in maps))
            self.assertIn(row["j"], [int(r["j"]) for r in maps if float(r[x]) == row["maximum"]])
            self.assertEqual(
                row["large_count"], sum(float(r[x]) - float(r[e]) >= 0.1 for r in maps)
            )
            self.assertEqual(row["small"], all(float(r[x]) + float(r[e]) <= 1.0e-4 for r in maps))
            self.assertEqual(row["lift_guarded"], max(float(r["upper"]) for r in lift))
            self.assertEqual(row["siip_guarded"], max(float(r["upper"]) for r in siip))

    def test_later_half_mixing(self):
        later = [r for r in self.data if r["p"] == 0.5 and r["layer"] > 1]
        for row in later:
            if row["drive"] == "none":
                self.assertEqual(row["maximum"], 0.0)
                self.assertEqual(row["possible_j"], "0|2|4|6|8")
        self.assertEqual(
            [(r["case"], r["width"], r["layer"]) for r in later if r["large_count"]],
            [("z11b", 4, 2)],
        )
