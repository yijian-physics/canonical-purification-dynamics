"""Independent invariants for the archived trajectories and the two projections."""

import math
import unittest

from transition_tdvp.cmi_loss_views import measurements as m


SEED_SOURCES = {
    "r11a": "economy-r11a",
    "r11b": "r11b",
    "r11c": "probe-r11c-seed",
    "r11d": "r11d",
    "low11b-0": "economy-low11b-0",
    "low11d-0": "resource-low11d-0",
}


class Measurements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.provenance = m.collect()
        cls.traces = {
            (run, method): [
                r for r in cls.data["events"] if r["run"] == run and r["method"] == method
            ]
            for run in SEED_SOURCES
            for method in ("local", "seed")
        }

    def test_coverage_and_provenance(self):
        self.assertEqual(tuple(self.provenance["original"]), ("r11a", "r11b", "r11c", "r11d"))
        self.assertEqual(tuple(self.provenance["fixed"]), ("low11b-0", "r11b", "low11d-0", "r11d"))
        self.assertEqual(len(self.data["events"]), 12 * 27)
        for method in ("local", "seed"):
            self.assertEqual(
                sum(r["op"] == "xx" for run in m.ORIGINAL for r in self.traces[run, method]), 100
            )
            for run, source in SEED_SOURCES.items():
                rows = self.traces[run, method]
                self.assertEqual([r["event"] for r in rows], list(range(-1, 26)))
                self.assertEqual([r["op"] for r in rows], ["common", "input"] + ["xx"] * 25)
                self.assertEqual({r["source"] for r in rows}, {source if method == "seed" else run})
                self.assertEqual({r["tag"] for r in rows}, {"seed" if method == "seed" else "main"})

    def test_sweep_coordinates_and_both_errors(self):
        spatial = self.data["spatial"]
        self.assertEqual(len(spatial), 150)
        self.assertEqual(len({(r["run"], r["event"]) for r in spatial}), 150)
        for r in spatial:
            layer, i = divmod(r["k"] - 1, 5)
            self.assertEqual(
                (r["op"], r["layer"], r["index"], r["j"], r["j2"]),
                ("xx", layer + 1, i + 1, 2 * i, 2 * i + 2),
            )
            for method in ("local", "seed"):
                event = self.traces[r["run"], method][r["event"] + 1]
                self.assertEqual(r[method + "_raw_pct"], 100 * event["raw"])
                self.assertEqual(r[method + "_source"], event["source"])
                for w in ("4", "6"):
                    self.assertLessEqual(
                        abs(r["L" + w] - event["L" + w]), r["e" + w] + event["e" + w]
                    )

    def test_central_and_layer_end(self):
        spatial = {(r["run"], r["layer"]): r for r in self.data["spatial"] if r["j"] == 4}
        self.assertEqual(len(self.data["central"]), 30)
        for c in self.data["central"]:
            layer = c["layer"]
            s = spatial.pop((c["run"], layer))
            self.assertEqual(s, {key: c[key] for key in s})
            self.assertEqual((c["k"], c["end_k"]), (5 * layer - 2, 5 * layer))
            for method in ("local", "seed"):
                rows = self.traces[c["run"], method]
                prefix = [r for r in rows if r["event"] <= c["end_event"]]
                self.assertEqual(prefix[-1]["k"], c["end_k"])
                peak = max(prefix, key=lambda r: r["raw"] + r["radius"] + 2e-6)
                self.assertEqual(c[method + "_end_peak_event"], peak["event"])
                self.assertEqual(
                    c[method + "_end_worst_pct"], 100 * (peak["raw"] + peak["radius"] + 2e-6)
                )
        self.assertFalse(spatial)

    def test_first_nonpass_and_bands(self):
        self.assertEqual(len(self.data["paths"]), 12)
        for s in self.data["paths"]:
            run = s["run"]
            band = (
                "small"
                if run.startswith("low")
                else "middle"
                if run in ("r11a", "r11c")
                else "large"
            )
            self.assertEqual((s["band4"], s["band6"]), (band, band))
            self.assertEqual(s["complete"], 1)
            if s["method"] == "local" and run in m.ORIGINAL:
                layer = 5 if run in ("r11a", "r11c") else 1
                self.assertEqual(
                    (s["status"], s["first"], s["first_layer"], s["first_j"]),
                    ("miss", 5 * layer - 3, layer, 2),
                )
            else:
                self.assertEqual((s["status"], s["first"]), ("pass", ""))

    def test_loss_signatures(self):
        central = [r for r in self.data["central"] if r["run"] == "r11a"]
        self.assertAlmostEqual(central[0]["L4"], 6.048644e-5, delta=1e-11)
        self.assertAlmostEqual(central[-1]["L4"], 2.8667595e-3, delta=1e-10)
        for w in ("4", "6"):
            self.assertLess(min(r["L" + w] for r in self.data["spatial"]), 0)
            for r in self.data["spatial"]:
                if r["run"] in ("r11b", "r11d") and r["layer"] > 1:
                    self.assertLessEqual(abs(r["L" + w]), r["e" + w])

    def test_bad_joins(self):
        a, b = (self.traces["r11a", method] for method in ("local", "seed"))
        for bad in [
            b[:-1],
            b + [b[-1]],
            b[:-1] + [dict(b[-1], q=0.5)],
            b[:-1] + [dict(b[-1], L6=1.0)],
        ]:
            with self.assertRaises(ValueError):
                m.pair_rows(a, bad)

    def test_rotation_has_its_own_event(self):
        traces = {}
        for method in ("local", "seed"):
            rows = self.traces["r11a", method]
            rotation = dict(
                rows[0],
                op="rotate",
                layer=2,
                event=6,
                k=5,
                raw=0.02,
                lower=0.02 - 2e-6,
                upper=0.02 + 2e-6,
                point="miss",
            )
            changed = rows[:7] + [rotation] + [dict(r, event=r["event"] + 1) for r in rows[7:12]]
            traces[method] = list(m.history(changed))
        spatial = m.pair_rows(traces["local"], traces["seed"][::-1])
        self.assertEqual([r["event"] for r in spatial], [1, 2, 3, 4, 5, 7, 8, 9, 10, 11])
        self.assertTrue(traces["local"][7]["first"])
        self.assertTrue(spatial[5]["local_diagnostic"])
        center = m.central_rows(spatial, traces)
        self.assertEqual(center[1]["seed_end_peak_event"], 6)
        self.assertEqual(center[1]["local_end_prefix"], "miss")

    def test_guard_and_history(self):
        self.assertEqual(m.grade(0.01 - 2e-6, 0)[2], "uncertain")
        self.assertEqual(m.grade(0.01 + 2e-6, 0)[2], "miss")
        for first in (-1, 0):
            samples = []
            for event in (-1, 0, 1):
                raw = 0.01 if event == first else 0.0
                lo, hi, point = m.grade(raw, 0)
                samples.append(
                    dict(event=event, raw=raw, radius=0, lower=lo, upper=hi, point=point)
                )
            rows = list(m.history(samples))
            self.assertEqual(rows[-1]["prefix"], "uncertain")
            self.assertEqual(rows[-1]["peak_event"], first)
            self.assertEqual([r["event"] for r in rows if r["first"]], [first])

    def test_loss_thresholds(self):
        for x, e, band in [
            (1e-4, 0, "small"),
            (0.1, 0, "large"),
            (0.01, 0, "middle"),
            (1e-4, 1e-9, "uncertain"),
            (0.1, 1e-9, "uncertain"),
        ]:
            rows = [dict(op="rotate"), dict(op="xx", L4=x, e4=e)]
            self.assertEqual(m.classify(rows, 4)["band4"], band)
        for x, e in [(math.nan, 0), (0.1, -1e-9)]:
            with self.assertRaises(ValueError):
                m.classify([dict(op="xx", L4=x, e4=e)], 4)
