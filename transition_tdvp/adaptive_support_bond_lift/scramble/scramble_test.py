"""Adversarial checks for the observer and audit, without invoking a solver."""

from copy import deepcopy
import unittest

from .audit import arm, contact, match, records, score


class TestScramble(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states, _ = records()

    def test_no_early_checkpoint_loss_hidden(self):
        s = next(iter(self.states.values()))
        r = deepcopy(arm(s, "ranked"))
        r["steps"].insert(1, [0.02, 0.012])
        with self.assertRaises(AssertionError):
            score(s, r)

    def test_memory_budget_precedes_score(self):
        s = next(iter(self.states.values()))
        r = deepcopy(arm(s, "ranked"))
        r.update(cost=4.1, total=4.1 + s["prep"])
        with self.assertRaises(AssertionError):
            score(s, r)
        r["decision"] = "budget"
        score(s, r)

    def test_rejected_reach_counts(self):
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

    def test_true_preservation_and_contact(self):
        s = self.states["new", "interacting", "preserve", 512950, 16]
        t = self.states["new", "far9", "preserve", 512950, 16]
        self.assertTrue(contact(s, arm(s, "wide")["entry"]["queries"]))
        self.assertFalse(contact(t, arm(t, "wide")["entry"]["queries"]))
        self.assertLess(arm(t, "wide")["fit_drift"], 1.0e-10)

    def test_detect_corrupt_cut(self):
        s = next(iter(self.states.values()))
        r = deepcopy(arm(s, "joint"))
        r["entry"]["cuts"][-1]["discard"] += 0.001
        with self.assertRaises(AssertionError):
            match(s, r)

    def test_fixed_and_actual_labels(self):
        s = self.states["new", "early", "change", 512950, 16]
        r = deepcopy(arm(s, "wide"))
        r["actual"]["loss"] += 0.001
        with self.assertRaises(AssertionError):
            match(s, r)


if __name__ == "__main__":
    unittest.main()
