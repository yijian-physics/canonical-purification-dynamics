"""Audit the frozen schedules and independent physical logs, without solver outputs."""

import math
import unittest

import numpy as np

from ..multilayer_scaling.config import read
from .observer import _pulse, channel_check
from .protocol import DATA, HERE, ROOT, decode, hash_obj, sha

# External checks from the protocol, rounded to four decimal places.
EXPLORATORY = {
    "bhalf": {
        4: [0.2323, 0.2168, 0.3513, 0.2402, 0.2813],
        6: [0.1204, 0.2168, 0.1111, 0.2015, 0.2425],
    },
    "dhalf": {
        4: [0.2651, 0.1624, 0.2843, 0.2118, 0.2355],
        6: [0.1450, 0.1624, 0.0728, 0.1481, 0.1712],
    },
}
PROB = {"weak": 2e-6, "half": 0.5, "zero": 0.0, "40": 0.4}


def raw(c):
    return read(DATA / "reference" / f"{c}.json.gz")


class PhysicsTests(unittest.TestCase):
    def test_schedule_and_input(self):
        plan = read(DATA / "plan.json")
        self.assertEqual((plan["n"], plan["M"], plan["t"]), (11, 25, math.log(2)))
        self.assertEqual(
            plan["order"],
            ["bweak", "bhalf", "dweak", "dhalf", "bzero", "dzero", "b40", "d40"],
        )
        self.assertEqual(set(plan["configs"]), set(plan["order"]))
        for c, cfg in plan["configs"].items():
            with self.subTest(case=c):
                v, p = (0.0 if c[0] == "b" else 0.5), PROB[c[1:]]
                self.assertEqual((cfg["v"], cfg["p"]), (v, p))
                src = HERE.parent / "multilayer_scaling" / "inputs" / f"11{c[0]}.npz"
                self.assertEqual(ROOT / cfg["source"], src)
                self.assertEqual(cfg["sha256"], sha(src))
                self.assertEqual(cfg["digest"], read(src.with_suffix(".json"))["hash"])
                log = raw(c)
                self.assertEqual(log["case"], c)
                self.assertEqual(log["schedule"], hash_obj(cfg["events"]))
                self.assertEqual(log["schedule"], cfg["schedule_sha256"])
                self.assertEqual(log["implementation"], sha(HERE / "observer.py"))
                self.assertEqual((len(cfg["events"]), len(log["rows"])), (29, 29))
                for i, (event, row) in enumerate(zip(cfg["events"], log["rows"])):
                    layer, pos = divmod(i, 6)
                    expected = {
                        "event": i + 1,
                        "k": 5 * layer + min(pos + 1, 5),
                        "layer": layer + 1,
                        "j": 2 * pos if pos < 5 else 2 * layer,
                        "op": "bath" if pos < 5 else "kick",
                    }
                    if pos < 5:
                        expected["q"] = p
                    else:
                        # Independent matrix exponentials verify the recorded right-first product.
                        np.testing.assert_allclose(
                            decode(event["U"]), _pulse(v), rtol=0, atol=1e-13
                        )
                    self.assertEqual(
                        {k: x for k, x in event.items() if k != "U"}, expected
                    )
                    self.assertEqual({k: row[k] for k in expected}, expected)
                    self.assertEqual(row["partition_j"], 2 * pos if pos < 5 else 4)

    def test_dense_witnesses(self):
        validation = read(DATA / "validation.json")
        self.assertEqual(validation["root_radius"], 2e-7)
        self.assertEqual(validation["loss_radius"], 1e-10)
        self.assertEqual([x["v"] for x in validation["cases"]], [0.0, 0.5])
        for case in validation["cases"]:
            self.assertEqual((case["n"], case["t"], case["p"]), (9, math.log(2), 0.5))
            self.assertEqual((case["bath_maps"], case["kicks"]), (20, 4))
            changes = case["max_bath_change_per_layer"]
            self.assertEqual(len(changes), 5)
            self.assertTrue(all(x > 1e-10 for x in changes))
            witness = case["channel_commutator_on_vacuum"]
            self.assertAlmostEqual(witness, channel_check(case["v"]), delta=1e-13)
            self.assertAlmostEqual(witness, 1 / math.sqrt(2), delta=1e-13)
            for fields, limit in (
                ("gate outside_even", 1e-13),
                (
                    "density density_change trace_error hermiticity root_residual root_hermiticity",
                    1e-11,
                ),
                ("negative_mass", 1e-12),
                ("entropy cmi_before cmi_after bath_loss kick_loss", 1e-10),
                ("root root_covariance score", 2e-7),
            ):
                for k in fields.split():
                    self.assertTrue(0 <= case["max_abs"][k] < limit, k)

    def test_physicality_and_signed_loss(self):
        for family in ("b", "d"):
            initial = raw(family + "half")["initial"]
            for tag, p in PROB.items():
                c = family + tag
                log = raw(c)
                self.assertEqual(log["initial"], initial)
                h2 = -p * math.log(p) - (1 - p) * math.log1p(-p) if p else 0.0
                prev = initial
                for i, row in enumerate([initial, *log["rows"]]):
                    with self.subTest(case=c, event=i):
                        self.assertRegex(row["root_sha256"], r"^[a-f0-9]{64}$")
                        for k in (
                            "hermiticity",
                            "trace_error",
                            "root_residual",
                            "root_hermiticity",
                        ):
                            self.assertTrue(0 <= row[k] < 1e-11, k)
                        self.assertTrue(0 <= row["negative_mass"] <= 1e-12)
                        self.assertTrue(-1e-12 <= row["min_eigenvalue"] <= 1 / 1024)
                        self.assertTrue(0 <= row["entropy"] <= math.log(1024) + 1e-10)
                        if i == 0:
                            continue
                        gain = row["entropy"] - prev["entropy"]
                        self.assertAlmostEqual(gain, row["entropy_gain"], delta=1e-14)
                        kick = row["op"] == "kick"
                        self.assertTrue(0 <= row["change"] <= math.sqrt(2) + 1e-11)
                        if kick:
                            self.assertLess(abs(gain), 1e-10)
                            self.assertGreater(row["change"], 1e-10)
                            self.assertTrue(0 <= row["root_covariance"] < 2e-7)
                        else:
                            self.assertTrue(-1e-10 <= gain <= h2 + 1e-10)
                            if not p:
                                self.assertEqual(row["change"], 0.0)
                                self.assertEqual(
                                    row["root_sha256"], prev["root_sha256"]
                                )
                        for w in (3, 4, 5, 6):
                            loss, e = row[f"L{w}"], row[f"e{w}"]
                            self.assertEqual(e, 1e-10)
                            before, after = row[f"cmi_before{w}"], row[f"cmi_after{w}"]
                            self.assertTrue(-e <= before <= 4 * math.log(2) + e)
                            self.assertTrue(-e <= after <= 4 * math.log(2) + e)
                            gap = abs(loss - (before - after))
                            self.assertLess(gap, e)
                            if kick:
                                self.assertNotIn(f"identity_gap{w}", row)
                                continue
                            self.assertAlmostEqual(
                                gap, row[f"identity_gap{w}"], delta=1e-15
                            )
                            self.assertTrue(-e <= loss <= gain + e)
                            if tag == "weak":
                                self.assertLessEqual(loss + e, h2)
                                self.assertLess(h2, 1e-4)
                            if not p:
                                self.assertEqual(loss, 0.0)
                        prev = row

    def test_later_drive_effect_and_maxima(self):
        for family in ("b", "d"):
            for tag, p in PROB.items():
                c = family + tag
                rows = raw(c)["rows"]
                baths = [
                    [r for r in rows if r["op"] == "bath" and r["layer"] == l]
                    for l in range(1, 6)
                ]
                kicks = [r for r in rows if r["op"] == "kick"]
                self.assertEqual([len(s) for s in baths], [5] * 5)
                self.assertEqual(len(kicks), 4)
                if p:
                    for layer in baths:
                        self.assertGreater(max(r["change"] for r in layer), 1e-10)
                if tag != "half":
                    continue
                for w, expected in EXPLORATORY[c].items():
                    maxima = [max(r[f"L{w}"] for r in layer) for layer in baths]
                    np.testing.assert_allclose(maxima, expected, rtol=0, atol=5e-5)
                    large = [
                        any(r[f"L{w}"] - r[f"e{w}"] >= 0.1 for r in layer)
                        for layer in baths
                    ]
                    self.assertEqual(large, [x >= 0.1 for x in expected])
                    self.assertLess(min(r[f"L{w}"] for r in kicks), -1e-4)


if __name__ == "__main__":
    unittest.main()
