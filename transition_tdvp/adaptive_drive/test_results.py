"""Independent reductions, threshold checks and path accounting."""

import csv
from datetime import datetime
from statistics import median
import unittest
from .design import CASES, DATA, KICK, POLICIES, config, graded, raw, tag, parent, read
from .tables import build


def rows(name):
    with (DATA / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = rows("events")
        cls.summary = rows("summary")
        cls.floor = rows("floors")
        cls.costs = rows("timings")

    def test_regeneration(self):
        build(True)
        self.assertEqual(len(self.summary), 4 * 11)
        self.assertEqual(len(self.summary), len(list((DATA / "scores").glob("*.gz"))))
        self.assertEqual(len(self.costs), len(list((DATA / "runs").glob("*.gz"))))
        expected = {(c, k) for c in CASES for k in POLICIES}
        self.assertEqual({(s["case"], s["policy"]) for s in self.summary}, expected)
        env = read(DATA / "environment.json")
        self.assertEqual(parent.sha(DATA / "plan.json"), env["sha256"])
        freeze = datetime.fromisoformat(env["frozen"]).timestamp()
        for c in CASES:
            self.assertEqual(config(c)["sha256"], parent.sha(parent.source(c)))
            self.assertEqual(config(c)["schedule_sha256"], parent.hash_obj(config(c)["events"]))
            self.assertEqual(sum(e["op"] == "kick" for e in config(c)["events"]), 4)
        for x in self.costs:
            r = read(raw(tag(x["case"], x["policy"], int(x["rep"]))))
            self.assertGreater(r["start_ns"] / 1e9, freeze)
            self.assertEqual(r["threads"], {k: "1" for k in parent.THREADS})

    def test_no_rejected_or_ungraded_pass(self):
        for s in self.summary:
            c, k = s["case"], s["policy"]
            seq = [x for x in self.events if x["case"] == c and x["policy"] == k]
            self.assertEqual([int(x["event"]) for x in seq], list(range(-1, len(seq) - 1)))
            finished = len(seq) == 31 and bool(seq[-1]["raw"])
            self.assertEqual(s["stop"] == "complete", finished)
            self.assertEqual(
                s["passed"] == "True", finished and all(float(x["upper"]) < 0.01 for x in seq)
            )
            for x in seq:
                if not x["raw"]:
                    self.assertEqual(x, seq[-1])
                    self.assertFalse(finished)
                    continue
                value = float(x["raw"])
                hi = value + 2e-7 + 2e-6
                lo = max(0, value - 2e-7 - 2e-6)
                self.assertTrue(value >= 0 and abs(float(x["upper"]) - hi) < 1e-13)
                self.assertAlmostEqual(float(x["lower"]), lo)
                self.assertEqual(
                    x["status"], "pass" if hi < 0.01 else "miss" if lo >= 0.01 else "uncertain"
                )
            first = next((int(x["event"]) for x in seq if x["status"] != "pass"), 30)
            self.assertEqual(int(s["prefix"]), first - 1)
            self.assertEqual(
                float(s["guarded_peak"]), max(float(x["upper"]) for x in seq if x["upper"])
            )
            if s["passed"] == "True":
                self.assertEqual(int(s["reps"]), 3)

    def test_matched_kicks_and_bath(self):
        for x in self.events:
            if not x["raw"] or x["op"] in ("input", "conversion"):
                continue
            t = tag(x["case"], x["policy"])
            a = read(raw(t))["calls"][int(x["event"]) - 1]
            if x["op"] == "kick":
                self.assertEqual(float(x["tolerance"]), KICK)
                self.assertLessEqual(float(x["discard"]), KICK**2 * (1 + 1e-10))
                self.assertLessEqual(float(x["displacement"]), KICK * 1.00001)
                self.assertLessEqual(abs(float(x["error_delta"])), float(x["displacement"]) + 2e-7)
            elif x["method"] == "lift":
                self.assertLessEqual(
                    float(x["discard"]), POLICIES[x["policy"]]["bath"] ** 2 * (1 + 1e-9)
                )
                w = int(x["width"])
                self.assertTrue(3 <= w <= 6)
                self.assertEqual(int(x["left"]), max(0, min(11 - w, int(x["j"]) - (w - 3) // 2)))
            else:
                self.assertEqual(a["backend"], "midpoint")
                self.assertFalse(a["info"]["orbit_allowed"])
                self.assertTrue(a["info"]["corrections"])
                if x["case"].endswith("half"):
                    self.assertEqual(a["info"]["exposures"][-1], 20.0)
        # If the input of map 3 passes, a single supported unitary cannot
        # reach the next target within 1% even after the largest tested split.
        for c in ("bhalf", "dhalf"):
            lower = min(
                float(x["lower"]) for x in self.floor if x["case"] == c and x["event"] == "3"
            )
            self.assertGreater(lower, 0.02 + 0.012001)
            for s in self.summary:
                if s["case"] != c or s["method"] != "lift":
                    continue
                j = read(graded(tag(c, s["policy"])))["states"]
                self.assertGreater(j[2]["raw"] + j[3]["raw"] + 0.012001, lower)
                self.assertLessEqual(int(s["first_miss"]), 3)

    def test_qualified_costs(self):
        best = rows("best")
        self.assertEqual([s["case"] for s in best], list(CASES))
        for s in self.summary:
            costs = [r for r in self.costs if r["case"] == s["case"] and r["policy"] == s["policy"]]
            for key in ("cpu", "wall"):
                self.assertEqual(float(s[key]), median(float(r[key]) for r in costs))
                for r in costs:
                    self.assertAlmostEqual(
                        float(r[key]),
                        sum(float(r[key + "_" + q]) for q in ("setup", "bath", "kick")),
                        places=8,
                    )
        for r in best:
            for m in ("lift", "siip"):
                candidates = [
                    s
                    for s in self.summary
                    if s["case"] == r["case"] and s["method"] == m and s["passed"] == "True"
                ]
                if candidates:
                    self.assertEqual(min(float(s["cpu"]) for s in candidates), float(r[m + "_cpu"]))
                else:
                    self.assertFalse(r[m + "_cpu"])
                    self.assertFalse(r["cpu_ratio"])
