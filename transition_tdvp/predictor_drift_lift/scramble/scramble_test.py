"""Adversarial observer and scoring checks, without production solver calls."""

from copy import deepcopy
import unittest

from . import baseline as b
from .audit import arm, contact, controls, match, matched, records, release


class TestScramble(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = records()
        cls.strong = cls.states["primary", "strong", "change", 120197, 0]

    def test_independent_sequences(self):
        train = {s for *_, s in b.inventory(False)}
        fresh = {s for *_, s in b.inventory(True)}
        self.assertEqual(fresh, set(b.SEEDS))
        self.assertFalse(train.intersection(fresh))

    def test_earlier_checkpoint_loss(self):
        s = self.strong
        r = deepcopy(arm(s, "ranked"))
        r["steps"].insert(1, [r["steps"][1][0] / 2, 0.012])
        with self.assertRaises(AssertionError):
            match(s, r)

    def test_budget_before_coverage(self):
        s = self.strong
        r = deepcopy(arm(s, "ranked"))
        r.update(cost=4.1, total=4.1 + s["prep"])
        with self.assertRaises(AssertionError):
            match(s, r)
        r["decision"] = "budget"
        match(s, r)

    def test_rejected_queries_count(self):
        s = next(
            s
            for s in self.states.values()
            if s["case"] == "bridge_low" and s["mode"] == "preserve" and s["d"] > 0
        )
        r = deepcopy(arm(s, "joint"))
        q = r["entry"]["queries"][0]
        q.update(off=0, r=8)
        self.assertTrue(contact(s, [q]))
        with self.assertRaises(AssertionError):
            match(s, r)

    def test_nominal_and_disjoint_controls(self):
        s = self.states["fresh", "interacting", "preserve", b.SEEDS[0], 16]
        t = self.states["fresh", "far9", "preserve", b.SEEDS[0], 16]
        self.assertTrue(contact(s, [{"off": 0, "r": 8}]))
        self.assertFalse(contact(t, [{"off": 0, "r": 8}]))
        for kind in ("joint", "adaptive"):
            self.assertFalse(contact(t, arm(t, kind)["entry"]["queries"]))
            self.assertLess(arm(t, kind)["fit_drift"], 1e-10)

    def test_width_and_cut_integrity(self):
        s = self.strong
        for change in ("width", "cut"):
            r = deepcopy(arm(s, "joint"))
            if change == "width":
                r["actual"]["loss"] += 0.001
            else:
                r["entry"]["cuts"][-1]["discard"] += 0.001
            with self.assertRaises(AssertionError):
                match(s, r)

    def test_exact_column_oracle(self):
        z = deepcopy(self.strong["matched"])
        z["oracle"] += 0.001
        with self.assertRaises(AssertionError):
            matched(self.strong, z)

    def test_cold_equivalence(self):
        s = deepcopy(self.strong)
        arm(s, "drift")["numerical_pre"] += 0.001
        with self.assertRaises(AssertionError):
            controls(s)

    def test_release_requires_paired_coverage_and_cost(self):
        panel = {k: deepcopy(s) for k, s in self.states.items() if s["group"] == "primary"}
        self.assertFalse(release(dict(list(panel.items())[:-1]))["gate"])
        winners = [s for s in panel.values() if arm(s, "adaptive")["decision"] == "pass"]
        for s in winners[:13]:
            arm(s, "joint")["decision"] = "budget"
        self.assertFalse(release(panel)["gate"])
        for s in panel.values():
            arm(s, "joint").update(
                decision=arm(s, "adaptive")["decision"], cost=3.1 * arm(s, "adaptive")["cost"]
            )
        self.assertFalse(release(panel)["gate"])


if __name__ == "__main__":
    unittest.main()
