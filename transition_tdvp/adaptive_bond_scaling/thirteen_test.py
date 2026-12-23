"""Offline checks for complete 13-spin interacting reference records."""

import csv
import unittest

import numpy as np

from .design import DATA, design, hash_obj, read, ref
from .thirteen import LOSS_RADIUS, ROOT_RADIUS, WIDTHS
from .thirteen_checks import estimate


class BellTest(unittest.TestCase):
    def test_schedule(self):
        for case in ("13dweak", "13dhalf"):
            n, v, p, events = design(case, 5)
            a = read(ref(case))
            self.assertEqual((a["n"], a["v"], a["p"], a["D"], a["observer"]), (n, v, p, 5, "bell"))
            self.assertEqual(a["schedule"], hash_obj(events))
            self.assertEqual(len(a["rows"]), len(events))
            self.assertEqual(a["radius"], ROOT_RADIUS)
            last = a["initial"]
            for e, r in zip(events, a["rows"]):
                for key in ("event", "k", "layer", "op", "j"):
                    self.assertEqual(e[key], r[key])
                self.assertLess(r["cast_error"], 5e-8)
                self.assertAlmostEqual(r["entropy"] - last["entropy"], r["entropy_gain"], places=12)
                self.assertLessEqual(r["omitted"], r["envelope"] + 2 * ROOT_RADIUS)
                self.assertEqual(r["omit_radius"], 2 * ROOT_RADIUS)
                if r["op"] == "kick":
                    self.assertEqual(r["partition_j"], n // 2 - 1)
                    self.assertAlmostEqual(r["omitted"], last["omitted"], places=10)
                    self.assertLess(abs(r["entropy_gain"]), LOSS_RADIUS)
                else:
                    self.assertEqual(e["q"], r["q"])
                    self.assertEqual(r["partition_j"], r["j"])
                    h2 = -p * np.log(p) - (1 - p) * np.log1p(-p)
                    for w in WIDTHS:
                        self.assertEqual(r[f"e{w}"], LOSS_RADIUS)
                        self.assertGreaterEqual(r[f"L{w}"], -LOSS_RADIUS)
                        self.assertLessEqual(r[f"L{w}"], h2 + LOSS_RADIUS)
                    if r.get("unchanged"):
                        self.assertEqual(p, 0.5)
                        self.assertEqual(last["omitted"], r["omitted"])
                        self.assertEqual(last["entropy"], r["entropy"])
                    else:
                        self.assertGreater(r["min_eigenvalue"], 0)
                        self.assertLess(
                            max(
                                r[key]
                                for key in (
                                    "hermiticity",
                                    "negative_mass",
                                    "trace_error",
                                    "root_residual",
                                    "norm_error",
                                )
                            ),
                            1e-11,
                        )
                last = r

    def test_support(self):
        with (DATA / "thirteen_w3.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2 * 30 * 4)
        self.assertEqual(len({(r["case"], r["k"], r["goal"]) for r in rows}), len(rows))
        for r in rows:
            self.assertEqual(r["left"], r["j"])
            self.assertEqual(int(r["width_tested"]), 3)
            d, eps, tol = (float(r[k]) for k in ("floor", "radius", "tol"))
            self.assertLess(float(r["sq_identity_gap"]), 1e-10)
            self.assertLess(d, float(r["identity"]) + eps)
            self.assertEqual(int(r["w_min"]), 4 if d - eps >= tol else 3)
            self.assertEqual(int(r["w_max"]), 3 if d + eps < tol else 13)
            if r["case"] == "13dweak":
                self.assertEqual(int(r["w_max"]), 3)

    def test_independent_checks(self):
        a = read(DATA / "thirteen_checks.json")
        self.assertEqual({r["case"] for r in a["overlap"]}, {"9dhalf", "9dweak"})
        for item in a["overlap"]:
            self.assertEqual(item["events"], 24)
            for key, err in item["max_abs"].items():
                self.assertLess(err, ROOT_RADIUS if key in ("root", "omitted") else LOSS_RADIUS)
        self.assertLess(a["preparation"]["density_gap"], 1e-13)
        self.assertLess(a["preparation"]["density_rad"], 1e-15)
        for case, r in estimate(a["preparation"]).items():
            for key, value in r.items():
                self.assertAlmostEqual(a["sensitivity"][case][key], value, places=14)
            self.assertLess(r["sensitivity"] + r["maximum_cast"], ROOT_RADIUS)


if __name__ == "__main__":
    unittest.main()
