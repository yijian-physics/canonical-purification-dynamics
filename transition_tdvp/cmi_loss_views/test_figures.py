"""Check values and drawing decisions independently of rendered page inspection."""

import unittest

from . import figures as f
from . import measurements as m


class Trace(f.Page):
    """Capture individual artists in data coordinates."""

    def __init__(self):
        super().__init__(None)
        self.markers = []
        self.bars = []
        self.segments = []
        self.crosses = []

    def marker(self, x, y, *style):
        self.markers.append((x, y))

    def line(self, x, y, x2, y2, color, width, dash):
        self.segments.append((x, y, x2, y2, bool(dash)))

    def interval(self, x, lo, hi, color):
        self.bars.append((x, lo, hi))

    def cross(self, x, y):
        self.crosses.append((x, y))


class Views(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, _ = m.collect()

    def draw(self, key, central, field):
        view = "central" if central else "spatial"
        rows = [r for r in self.data[view] if r["run"] == key]
        paths = {r["method"]: r for r in self.data["paths"] if r["run"] == key}
        fn = f.central_curves if central else f.spatial_curves
        trace = Trace()
        trace.series(key, 0, lambda y: y, fn(rows, paths, field), central)
        return trace

    def test_spatial_values_and_intervals(self):
        for key in m.RUNS:
            rows = [r for r in self.data["spatial"] if r["run"] == key]
            for field in ("L4", "L6", "local_raw_pct", "seed_raw_pct"):
                trace = self.draw(key, False, field)
                self.assertEqual(trace.markers, [(f.x_at(0, r["index"]), r[field]) for r in rows])
                self.assertEqual(len(trace.segments), 20)
                if field in ("L4", "L6"):
                    self.assertEqual(
                        trace.bars,
                        [
                            (
                                f.x_at(0, r["index"]),
                                r[field] - r["e" + field[1]],
                                r[field] + r["e" + field[1]],
                            )
                            for r in rows
                        ],
                    )
                    self.assertFalse(any(seg[-1] for seg in trace.segments))

    def test_temporal_values_and_off_center_marks(self):
        for key in m.RUNS:
            rows = [r for r in self.data["central"] if r["run"] == key]
            for field, columns in [
                ("loss", ("L4", "L6")),
                ("raw", ("local_raw_pct", "seed_raw_pct")),
                ("worst", ("local_end_worst_pct", "seed_end_worst_pct")),
            ]:
                trace = self.draw(key, True, field)
                self.assertEqual(
                    trace.markers, [(f.x_at(0, r["layer"]), r[c]) for c in columns for r in rows]
                )
                self.assertEqual(trace.crosses, [])
                self.assertEqual(len(trace.segments), 8)

    def test_diagnostic_continuations(self):
        for key in m.ORIGINAL:
            k = 22 if key in ("r11a", "r11c") else 2
            lift = self.draw(key, False, "local_raw_pct")
            self.assertEqual(lift.crosses, [lift.markers[k - 1]])
            self.assertEqual(
                [s[-1] for s in lift.segments], [i > k for i in range(1, 26) if i % 5 != 1]
            )
            for field in ("raw", "worst"):
                trace = self.draw(key, True, field)
                self.assertEqual(
                    [s[-1] for s in trace.segments], [i > k for i in (8, 13, 18, 23)] + [False] * 4
                )
            self.assertFalse(self.draw(key, False, "seed_raw_pct").crosses)

    def test_signed_transform(self):
        self.assertLess(f.scale("loss", -1e-14), f.scale("loss", 0))
        for axis, (_, lower, upper, ticks) in f.AXES.items():
            values = [f.scale(axis, t) for t in (lower, *ticks, upper)]
            self.assertTrue(all(a < b for a, b in zip(values, values[1:])))
