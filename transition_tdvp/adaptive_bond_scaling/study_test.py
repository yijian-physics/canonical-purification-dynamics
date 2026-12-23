"""Self-contained checks of experiment identity, grades and interpretation."""

import csv
import unittest

import numpy as np

from ..adaptive_drive.design import graded as historic
from ..dynamical_markov.spatial_reference import chain_distance, prefix_root
from ..multilayer_scaling.worker import digest, load
from ..noncommuting_drive import protocol
from .design import (
    DATA,
    SIZES,
    P,
    T,
    design,
    grade,
    hash_obj,
    log,
    name,
    path,
    read,
    ref,
    sha,
)
from .score import dense


class Study(unittest.TestCase):
    def test_frozen(self):
        inputs = read(DATA / "system.json")["inputs"]
        for n in SIZES:
            for c in "bd":
                f = path(f"{n}{c}weak")
                if f.stem in inputs:
                    x = inputs[f.stem]
                    self.assertEqual(sha(f), x["sha"])
                    a = load(f)
                    self.assertEqual(len(a), n)
                    self.assertEqual(digest(a), x["digest"])
                    if c == "b" and n > 9:
                        self.assertLess(chain_distance(a, prefix_root(n, T)), 1.0e-7)
        for c in protocol.ORDER[:4]:
            _, v, p, events = design("11" + c, 5)
            self.assertEqual(events, protocol.schedule(v, p))
        self.assertEqual(
            [e["j"] for e in design("19bhalfbulk")[-1] if e["op"] == "kick"], [4, 6, 8, 10]
        )
        for n in SIZES:
            for depth in (5, 10, 20):
                events = design(f"{n}dweak", depth)[-1]
                self.assertEqual(events[-1]["k"], n // 2 * depth)
                self.assertEqual(
                    [e["j"] for e in events if e["op"] == "kick"],
                    [2 * (j % (n // 2)) for j in range(depth - 1)],
                )

    def test_clocks(self):
        for c in ("9buniform", "9duniform", "9bsplit", "9dsplit"):
            d = read(ref(c))
            q = d["rows"]
            self.assertEqual(d["schedule"], hash_obj(design(c, d["D"])[-1]))
            for r in q:
                if r["op"] == "bath":
                    for w in (4, 6):
                        self.assertLessEqual(r[f"L{w}"] + r[f"e{w}"], 1.0e-4)
            if "uniform" in c:
                self.assertEqual(len(q), 499)
                self.assertGreater(q[373]["omitted"] - q[373]["omit_radius"], 0.013)
                self.assertGreater(q[-1]["omitted"] - q[-1]["omit_radius"], 0.016)
            else:
                a = read(ref(c[:2] + "merged"))["rows"]
                self.assertEqual(len(q), 324)
                self.assertAlmostEqual((1 - 2 * P["split"]) ** 16, 1 - 2 * P["merged"], 14)
                for i, u in enumerate(a, 1):
                    j = 16 * (i - i // 5) + i // 5
                    self.assertLess(abs(u["omitted"] - q[j - 1]["omitted"]), 4e-7)
                    if u["op"] == "bath":
                        self.assertLess(q[j - 1]["endpoint_density_gap"], 1e-12)
                        for w in (4, 6):
                            self.assertLess(abs(u[f"L{w}"] - q[j - 1][f"group_L{w}"]), 2.0e-10)
        self.assertLess(max(x["root_gap"] for x in read(DATA / "diagnostics.json")["groups"]), 4e-7)

    def test_reproduction(self):
        for key in (30, 500, 1500, 3000, 5000, 8000, 12000):
            old = read(historic(f"dweak-tail{key}-1"))["states"]
            now = read(grade(name("11dweak", 5, "tail" + str(key))))["states"][1:]
            self.assertEqual(len(now), 30)
            for a, b in zip(old, now):
                self.assertEqual(a["digest"], b["digest"])
                self.assertAlmostEqual(a["raw"], b["raw"], 11)
        replay = read(DATA / "cap_control.json")
        self.assertEqual((replay[-1]["event"], replay[-1]["point"]), (12, "miss"))
        diag = read(DATA / "diagnostics.json")
        self.assertGreater(diag["caps"][0]["raw"], 0.077)
        self.assertLess(diag["caps"][2]["raw"], 0.005)
        for x in diag["failures"]:
            self.assertLessEqual(x["incoming_floor"], x["post"] + x["split_shift"] + 1e-9)
            self.assertLessEqual(abs(x["exact_input_floor"] - x["incoming_floor"]), x["pre"] + 1e-9)

    def test_slabs(self):
        # Signed test including a component orthogonal to the reference parity.
        for i in (0, 1):
            a = [np.eye(4)[0].reshape(1, 4, 1) for _ in range(13)]
            a[-1] = -np.eye(4, dtype=complex)[3 * i].reshape(1, 4, 1)
            b = np.zeros((4096, 4096), np.float32)
            b[0, 0] = 1
            self.assertAlmostEqual(dense(a, b), 2.0 if not i else 2**0.5, 10)

    def test_reporting(self):
        with (DATA / "pairs.csv").open() as f:
            for q in csv.DictReader(f):
                self.assertEqual(q["both"] == "True", bool(q["cpu_ratio"]))
                self.assertEqual(
                    int(q["common_events"]), min(int(q[k + "_prefix"]) for k in ("siip", "lift"))
                )
        with (DATA / "timing.csv").open() as f:
            for t in csv.DictReader(f):
                r = read(log(name(t["case"], int(t["D"]), t["policy"], int(t["rep"]))))
                self.assertLessEqual(r["start_ns"], r["end_ns"])
                if t["passed"] == "True":
                    self.assertEqual(t["stop"], "complete")
                    self.assertLess(float(t["peak"]), 0.01)


if __name__ == "__main__":
    unittest.main()
