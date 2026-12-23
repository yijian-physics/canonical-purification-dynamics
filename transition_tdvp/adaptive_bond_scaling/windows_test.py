"""Dense SVD cross-checks, exhaustive archive validation and seam-isometry tests."""

import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..adaptive_drive.floor import unfold
from .design import design
from .windows import (
    DATA,
    NUMERIC,
    PLAN,
    RADIUS,
    by_layer,
    checked,
    minima,
    optimum,
    read,
    schedule,
)


def indexed():
    return {
        (r["case"], int(r["layer"]), int(r["j"]), int(r["left"]), int(r["width"])): float(
            r["floor"]
        )
        for r in read(DATA / "windows.csv.gz")
        if r["case"] in ("9bweak", "9bhalf", "11bweak", "11bhalf", "11dweak", "11dhalf")
        and int(r["layer"]) <= 5
    }


class SupportTests(unittest.TestCase):
    def test_direct_svd(self):
        rng = np.random.default_rng(57)
        for n, left, w in ((7, 0, 3), (7, 1, 4), (6, 2, 4), (5, 1, 3)):
            size = 1 << (n - 1)
            ix = np.arange(size)
            even = np.sort(ix ^ (ix << 1))

            def full(z, n=n, even=even, left=left, w=w):
                x = np.zeros((2**n, 2**n), complex)
                x[np.ix_(even, even)] = z
                return unfold(x, left, w)

            def random(hermitian, size=size):
                z = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
                if hermitian:
                    z = z @ z.conj().T
                return z / np.linalg.norm(z)

            for h in (False, True):
                x, y = random(h), random(h)
                a, b = full(x), full(y)
                u, s, vh = np.linalg.svd(b @ a.conj().T)
                d, overlap, gap = optimum(x, y, n, left, w, h)
                self.assertAlmostEqual(overlap, s.sum(), delta=1e-12)
                self.assertAlmostEqual(d, np.linalg.norm((u @ vh) @ a - b), delta=1e-12)
                self.assertLess(gap, 1e-12)

    def test_archive(self):
        windows = read(DATA / "windows.csv.gz")
        mins = read(DATA / "windows_min.csv.gz")
        layers = read(DATA / "windows_layer.csv.gz")
        for case, (n, v, p, depth, _) in PLAN.items():
            n1, v1, p1, steps = design(case, depth)
            self.assertEqual((n1, v1, p1), (n, v, p))
            events = [s for s in steps if s["op"] == "bath"]
            results = []
            last = None
            bases = list(schedule(case))
            self.assertEqual(len(bases), len(events))
            for base, step in zip(bases, events):
                self.assertTrue(all(base[k] == step[k] for k in ("j", "k", "layer", "event")))
                rows = checked(windows, base)
                self.assertEqual(len(rows), (base["j"] + 1) * (n - base["j"] - 2))
                first = rows[0]
                if last is not None and last["layer"] == first["layer"]:
                    self.assertEqual(last["after_sha256"], first["before_sha256"])
                for key in ("before_sha256", "after_sha256"):
                    self.assertEqual(len(bytes.fromhex(first[key])), 32)
                last = first
                if first["identity_bound"]:
                    self.assertLess(float(first["identity_bound"]), 1e-12)
                    self.assertTrue(
                        all(
                            r["identity_bound"] == first["identity_bound"]
                            and float(r["floor"]) == 0
                            for r in rows
                        )
                    )
                results.extend(minima(base, rows))
            for row in results:
                self.assertEqual(next(mins), {k: str(v) for k, v in row.items()})
                self.assertLessEqual(row["w_lo"], row["width"])
                self.assertLessEqual(row["width"], row["w_hi"])
            for row in by_layer(results):
                self.assertEqual(next(layers), {k: str(v) for k, v in row.items()})
        for stream in windows, mins, layers:
            self.assertIsNone(next(stream, None))

    def test_chain_extension(self):
        # After kicks at 0,2,4 the first four dimers are still isolated from
        # the fifth dimer in the dual frame. Compare every covering window.
        measured = indexed()
        stats = defaultdict(list)
        for (case, layer, j, left, width), d in measured.items():
            if not case.startswith("9") or layer > 4:
                continue
            right = left + width - 1

            def larger(extra, case=case, layer=layer, j=j, left=left, width=width):
                return measured["11" + case[1:], layer, j, left, width + extra]

            if right < 8:
                stats["isometry"].append(abs(d - larger(0)))
            else:
                stats["complete"].append(abs(d - larger(2)))
                for extra in (0, 1):
                    stats["partial"].append(d - larger(extra))
                    if not left:
                        stats["decode"].append(larger(extra))
        self.assertEqual(
            {k: len(a) for k, a in stats.items()},
            {"isometry": 224, "complete": 128, "partial": 256, "decode": 64},
        )
        for values in stats.values():
            self.assertLess(max(values), NUMERIC)
        for case, goal in (("11bhalf", 0.04146), ("11dhalf", 0.015534)):
            min10 = min(measured[case, 5, 4, l, 10] for l in (0, 1))
            self.assertGreater(min10 - RADIUS, 0.01)
            self.assertAlmostEqual(min10, goal, delta=2e-6)

    def test_first_layer_classes(self):
        # Left/right margins are even. At width at most ten, a margin
        # >=8 cannot touch an edge. Check the 15 classes surviving at N>=11.
        from .dimer import RADIUS as uncertainty
        from .dimer import windows

        classes = {}
        for a in range(0, 9, 2):
            for b in range(0, 9, 2):
                if a + b < 8:
                    continue
                rows = list(windows(a + b + 3, a, 0.5))
                classes[a, b] = min(r["d"] for r in rows if r["width"] == 10)
                if a == b == 8:
                    nine = min(r["d"] for r in rows if r["width"] == 9)
                    self.assertGreater(nine - uncertainty, 0.01)
        self.assertEqual(len(classes), 15)
        self.assertLess(max(classes.values()) + uncertainty, 0.01)

    def test_prior_oracles(self):
        measured = indexed()
        # The baseline unfolded all spin words explicitly, including zeros.
        old = Path(__file__).resolve().parent.parent / "adaptive_drive/data/floors.csv"
        for r in read(old):
            key = "11" + r["case"], 1, int(r["j"]), int(r["left"]), 6
            self.assertAlmostEqual(measured[key], float(r["floor"]), delta=NUMERIC)
        from .dimer import windows

        for n in (9, 11):
            for p, kind in ((2e-6, "weak"), (0.5, "half")):
                for j in range(0, n - 2, 2):
                    for row in windows(n, j, p):
                        key = f"{n}b{kind}", 1, j, row["left"], row["width"]
                        self.assertAlmostEqual(measured[key], row["d"], delta=NUMERIC)


if __name__ == "__main__":
    unittest.main()
