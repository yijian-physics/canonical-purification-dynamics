"""Test both update interfaces and audit the published traces without solver replay."""

import csv
from datetime import datetime
import math
import unittest

import numpy as np

from factor_tdvp.tangent_solver import matrix_to_mpo
from ..multilayer_scaling.config import read
from ..multilayer_scaling.driven import matrix
from ..multilayer_scaling.grade import assess
from ..multilayer_scaling.worker import digest, load
from .fresh import select
from .grade import scored
from .protocol import (
    DATA,
    METHODS,
    ORDER,
    M,
    OPTIONS,
    CUT,
    LIMIT,
    THREADS,
    encode,
    gate,
    log,
    source,
    hash_obj,
    sha,
)
from .replay import contract
from .tables import band
from .worker import setup, advance, paired


def csvrows(name):
    with (DATA / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


class Interface(unittest.TestCase):
    def test_direct_conjugation(self):
        rng = np.random.default_rng(572)

        def random_matrix(d):
            return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

        x = random_matrix(32)
        a = x @ x.conj().T
        a /= np.linalg.norm(a)
        y = matrix_to_mpo(a, 5).tensors
        np.testing.assert_allclose(contract(y), a, atol=2e-13)
        for u in (gate(0), gate(0.5), np.linalg.qr(random_matrix(8))[0]):
            for j in [0, 1, 2]:
                full = np.kron(np.kron(np.eye(2**j), u), np.eye(2 ** (2 - j)))
                target = full @ a @ full.conj().T
                for m in METHODS:
                    ctrl, z = setup(y, m, M, OPTIONS[m])
                    out, info, _ = advance(ctrl, z, dict(j=j, op="kick", U=encode(u)), 30.0, CUT)
                    self.assertLess(np.linalg.norm(matrix(out) - target), 1e-12)
                    self.assertLess(info["discard"], 1e-22)
                approx, info = paired(y, j, u, CUT, cap=3)
                self.assertGreater(info["discard"], 0)
                displacement = math.hypot(
                    math.sqrt(info["discard"]), 1 - math.sqrt(1 - info["discard"])
                )
                self.assertAlmostEqual(
                    np.linalg.norm(matrix(approx) - target), displacement, places=12
                )

    def test_cutoffs(self):
        self.assertEqual(band(0, 1e-4), "small")
        self.assertEqual(band(0.1, 0.1), "large")
        self.assertEqual(band(0.09, 0.11), "uncertain")
        self.assertEqual(band(0.001, 0.099), "middle")
        self.assertEqual(assess(0.01, 2e-7)["point"], "uncertain")
        self.assertEqual(assess(0.01 - 2e-6, 0)["point"], "uncertain")
        self.assertEqual(assess(0.01001, 2e-7)["point"], "miss")


class Traces(unittest.TestCase):
    def test_inputs_grading_and_time(self):
        plan = read(DATA / "plan.json")
        frozen = datetime.fromisoformat(read(DATA / "environment.json")["frozen_utc"]).timestamp()
        verified = {r["tag"]: r for r in read(DATA / "replay.json")}
        expected = set()
        for c in ORDER:
            for m in METHODS:
                base = c + "-" + m
                events = plan["configs"][c]["events"]
                self.assertEqual(digest(load(source(c))), read(log(base))["input"])
                tags = {base: events}
                tags.update({f"fresh-{base}-{i}": [events[i - 1]] for i in select(c, m)})
                for tag, schedule in tags.items():
                    expected.add(tag)
                    r, s = read(log(tag)), read(scored(tag))
                    self.assertGreater(r["start_ns"] / 1e9, frozen)
                    self.assertGreater(r["end_ns"], r["start_ns"])
                    self.assertEqual(r["threads"], {k: "1" for k in THREADS})
                    self.assertEqual((r["M"], r["opts"], r["method"]), (25, OPTIONS[m], m))
                    self.assertEqual(hash_obj(schedule), r["schedule_sha256"])
                    self.assertEqual(s["source_log"], sha(log(tag)))
                    self.assertEqual(s["input"]["digest"], r["input"])
                    self.assertLess(s["input"]["raw"], 1e-7 if tag != base else 0.00002)
                    self.assertEqual(s["rows"][0]["digest"], r["entered"])
                    self.assertEqual(s["start"], schedule[0]["event"] - 1)
                    self.assertEqual(len(s["rows"]), 1 + sum("output" in a for a in r["calls"]))
                    self.assertEqual(verified[tag]["count"], 1 + len(s["rows"]))
                    self.assertLess(verified[tag]["max_abs"], 1e-11)
                    for x in [s["input"]] + s["rows"]:
                        d = x["raw"]
                        self.assertTrue(math.isfinite(d) and d >= 0)
                        self.assertEqual(x["radius"], 2e-7)
                        lo, hi = max(0, d - 2e-7 - 2e-6), d + 2e-7 + 2e-6
                        self.assertEqual((lo, hi), (x["lower"], x["upper"]))
                        self.assertEqual(
                            x["point"],
                            "pass" if hi < 0.01 else "miss" if lo >= 0.01 else "uncertain",
                        )
                    wall, cpu = r["setup"]["wall"], r["setup"]["cpu"]
                    self.assertLessEqual(len(r["calls"]), len(schedule))
                    self.assertNotEqual(r["stop"], "interrupted")
                    for k, a in enumerate(r["calls"]):
                        e = schedule[k]
                        self.assertTrue(
                            {i: x for i, x in e.items() if i != "U"}.items() <= a.items()
                        )
                        self.assertEqual(a["input"], s["rows"][k]["digest"])
                        wall += a["wall"]
                        cpu += a["cpu"]
                        self.assertEqual((wall, cpu), (a["elapsed"], a["cpu_sum"]))
                        self.assertGreater(a["rss"], 0)
                        if "output" not in a:
                            self.assertEqual(k, len(r["calls"]) - 1)
                            self.assertNotEqual(r["stop"], "complete")
                            self.assertIn(r["stop"], (a["info"]["status"], "budget", "nonfinite"))
                            continue
                        out = s["rows"][k + 1]
                        self.assertEqual((out["digest"], out["event"]), (a["output"], a["event"]))
                        if e["op"] == "bath" and m == "siip":
                            info = a["info"]
                            self.assertFalse(info["orbit_allowed"])
                            q = e["q"]
                            if q:
                                end = info["exposures"][-1]
                                self.assertAlmostEqual(
                                    end, 20.0 if q == 0.5 else -0.5 * math.log(1 - 2 * q)
                                )
                                self.assertEqual(a["backend"], "midpoint")
                                self.assertGreater(len(info["corrections"]), 0)
                            else:
                                self.assertEqual(a["backend"], "identity")
                    self.assertEqual((wall, cpu), (r["elapsed"], r["cpu_sum"]))
                    if r["stop"] == "complete":
                        self.assertEqual(len(s["rows"]), len(schedule) + 1)
                        self.assertLessEqual(wall, LIMIT)
            self.assertEqual(read(scored(c + "-lift"))["input"], read(scored(c + "-siip"))["input"])
        self.assertEqual(expected, set(verified))
        for folder in ["runs", "scores"]:
            self.assertEqual(
                expected, {p.name.split(".")[0] for p in (DATA / folder).glob("*.json.gz")}
            )

    def test_kicks_and_rank(self):
        tails = {
            (x["case"], x["event"], int(x["cut"])): float(x["lower32"]) for x in csvrows("tails")
        }
        for row in csvrows("kicks"):
            j = int(row["j"])
            a, b = float(row["pre"]), float(row["post"])
            self.assertLess(abs(float(row["exact"]) - a), 2e-7)
            self.assertLessEqual(abs(b - a), float(row["implementation_shift"]) + 2e-7)
            if row["method"] == "siip":
                self.assertLess(float(row["implementation_shift"]), 1e-9)
            else:
                self.assertLessEqual(max(int(row["after_left"]), int(row["after_right"])), 32)
                self.assertAlmostEqual(float(row["matched_error"]), b, delta=1e-8)
            for cut in (j + 1, j + 2):
                self.assertGreaterEqual(
                    float(row["matched_error"]), tails[row["case"], row["event"], cut]
                )
        for c in ("bzero", "dzero"):
            for m in METHODS:
                r = read(log(c + "-" + m))
                for a in r["calls"]:
                    if a["op"] == "bath":
                        self.assertEqual(a["input"], a["output"])

    def test_prefix_and_costs(self):
        events = csvrows("events")
        paths = csvrows("summary")
        self.assertEqual(len(paths), 16)
        for row in csvrows("matched"):
            c = row["case"]
            pair = [r for r in paths if r["case"] == c]
            self.assertEqual(int(row["through"]), min(int(r["prefix"]) for r in pair))
            for m in METHODS:
                seq = [x for x in events if x["case"] == c and x["method"] == m]
                i = next((i for i, x in enumerate(seq) if x["status"] != "pass"), len(seq))
                result = next(x for x in pair if x["method"] == m)
                self.assertEqual(int(result["prefix"]), int(seq[i - 1]["event"]))
                self.assertEqual(result["passed"] == "True", i == len(seq) == 31)
                self.assertEqual(
                    float(result["guarded_peak"]), max(float(x["upper"]) for x in seq if x["upper"])
                )
                for u in ("wall", "cpu"):
                    self.assertAlmostEqual(
                        sum(float(x[u]) for x in seq), float(result[u]), places=10
                    )
                    matched = sum(
                        float(x[u]) for x in seq if int(x["event"]) <= int(row["through"])
                    )
                    self.assertAlmostEqual(float(row[m + "_" + u]), matched, places=10)
