"""Capture actual page artists. Recompute all coordinates from the four source tables."""

import csv
import unittest
from collections import defaultdict

from . import figures as f


class Trace(f.Page):
    def __init__(self, data, name):
        super().__init__(None, data)
        self.plots = defaultdict(list)
        self.labels = {}
        self.bars = []
        self.crosses = []
        self.stops = []
        self.dashes = []
        getattr(self, name)()

    def panel(self, col, top, bottom, axis, *args, **kwargs):
        self.current = []
        self.plots[col].append((axis, self.current))
        self.normalize = lambda y: (bottom - y) / (bottom - top)
        super().panel(col, top, bottom, axis, *args, **kwargs)

    def marker(self, x, y, color, *style):
        self.current.append((x, self.normalize(y), color))

    def interval(self, x, lo, hi, color):
        self.bars.append((x, self.normalize(lo), self.normalize(hi), color))

    def stop(self, x, y):
        self.stops.append((x, self.normalize(y)))

    def cross(self, x, y):
        self.crosses.append((x, self.normalize(y)))

    def text(self, x, y, label, *args):
        self.labels[x, y] = str(label)

    def rect(self, *args):
        pass

    def line(self, x, y, x2, y2, color="", width=0, dash=()):
        if dash and color not in (f.ALERT, f.LIMIT):
            self.dashes.append((x2, self.normalize(y2), color))


class TestFigures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = f.Tables(f.DATA)

        def read(stem):
            with (f.DATA / (stem + ".csv")).open(newline="") as src:
                return list(csv.DictReader(src))

        cls.grades = read("events")
        cls.ref = read("reference")
        cls.layers = read("layers")
        cls.times = read("matched")

    def check_plot(self, col, index, axis, rows, timeline=False):
        name, actual = self.trace.plots[col][index]
        self.assertEqual(name, axis)
        self.assertEqual(len(actual), len(rows))
        for (x, y, color), (pos, value, series, radius, first, diagnostic) in zip(actual, rows):
            self.assertAlmostEqual(x, f.abscissa(col, pos, timeline, self.space))
            self.assertEqual(color, series)
            self.assertAlmostEqual(y, f.scale(value, axis), places=13)
            if first:
                self.misses.add((x, y))
            if diagnostic:
                self.dashes.append((x, y, color))
            if radius:
                self.bars.append(
                    (x, f.scale(value - radius, axis), f.scale(value + radius, axis), series)
                )

    def begin(self, name):
        self.trace = Trace(self.data, name)
        self.space = name == "spatial"
        self.misses, self.dashes, self.bars = set(), [], []

    def verify(self):
        self.assertEqual(self.misses, set(self.trace.crosses))
        self.assertCountEqual(self.dashes, self.trace.dashes)
        self.assertEqual(len(self.bars), len(self.trace.bars))

        def ordered(intervals):
            return sorted(intervals, key=lambda r: (r[0], r[3], r[1], r[2]))

        for lhs, rhs in zip(ordered(self.bars), ordered(self.trace.bars)):
            self.assertEqual(lhs[3], rhs[3])
            for a, b in zip(lhs[:3], rhs[:3]):
                self.assertAlmostEqual(a, b, places=13)

    def loss(self, c, w, view):
        expected = []
        for r in self.ref:
            if r["case"] != c or (r["op"] == "kick") != (view == "kick"):
                continue
            if view == "central" and int(r["k"]) not in (3, 8, 13, 18, 23):
                continue
            i = int(r["layer"])
            pos = {
                "time": int(r["event"]),
                "kick": int(r["event"]),
                "space": int(r["j"]) // 2 + 1,
                "central": i,
            }[view]
            color = f.LAYERS[i - 1] if view == "space" else f.WINDOWS[w // 2 - 2]
            expected.append((pos, float(r[f"L{w}"]), color, float(r[f"e{w}"]), False, False))
        return expected

    def errors(self, c, m, view):
        expected = []
        first = 30
        peak = 0
        for r in self.grades:
            if r["case"] != c or r["method"] != m or not r["raw"]:
                continue
            e = int(r["event"])
            if r["status"] != "pass":
                first = min(first, e)
            peak = max(peak, 100 * float(r["upper"]))
            if view == "space" and e <= 0:
                continue
            if view == "central" and (r["op"] != "bath" or int(r["j"]) != 4):
                continue
            if view == "peak" and not (r["op"] == "kick" or e == 29):
                continue
            pos = e if view == "time" else ((e - 1) % 6 + 1) if view == "space" else int(r["layer"])
            color = (
                f.LAYERS[int(r["layer"]) - 1]
                if view == "space"
                else f.METHOD_COLORS[int(m == "siip")]
            )
            y = peak if view == "peak" else 100 * float(r["raw"])
            dashed = (e >= first if view == "peak" else e > first) and (
                pos != 1 if view != "time" else e != -1
            )
            expected.append((pos, y, color, 0, e == first and view != "peak", dashed))
        return expected

    def test_spatial(self):
        self.begin("spatial")
        for i, c in enumerate(("bweak", "bhalf", "dweak", "dhalf")):
            for k, w in enumerate((4, 6)):
                self.check_plot(i, k, "strong" if i % 2 else "weak", self.loss(c, w, "space"))
            for k, m in enumerate(("lift", "siip")):
                self.check_plot(i, 2 + k, "error", self.errors(c, m, "space"))
        self.verify()

    def test_central(self):
        self.begin("central")
        for i, c in enumerate(("bweak", "bhalf", "dweak", "dhalf")):
            axis = "strong" if i % 2 else "weak"
            self.check_plot(i, 0, axis, self.loss(c, 4, "central") + self.loss(c, 6, "central"))
            maxima = []
            for w in (4, 6):
                for layer in range(1, 6):
                    x = [
                        r
                        for r in self.ref
                        if r["case"] == c and r["op"] == "bath" and int(r["layer"]) == layer
                    ]
                    peak = max(x, key=lambda r: float(r[f"L{w}"]))
                    maxima.append(
                        (layer, float(peak[f"L{w}"]), f.WINDOWS[w // 2 - 2], 0, False, False)
                    )
                    lo = max(float(r[f"L{w}"]) - float(r[f"e{w}"]) for r in x)
                    labels = "/".join(
                        r["j"] for r in x if float(r[f"L{w}"]) + float(r[f"e{w}"]) >= lo
                    )
                    self.assertEqual(
                        self.trace.labels[f.abscissa(i, layer, False), 426 + 16 * (w // 2 - 2)],
                        labels,
                    )
            self.check_plot(i, 1, axis, maxima)
            for k, view in enumerate(("central", "peak")):
                self.check_plot(
                    i, 2 + k, "error", self.errors(c, "lift", view) + self.errors(c, "siip", view)
                )
        self.verify()

    def test_chronology(self):
        self.begin("events")
        for n, c in enumerate(("bweak", "bhalf", "dweak", "dhalf", "bzero", "b40", "dzero", "d40")):
            i, k = n % 4, n // 4 * 3
            self.check_plot(
                i,
                k,
                "weak" if i % 2 == 0 else "strong",
                self.loss(c, 4, "time") + self.loss(c, 6, "time"),
                True,
            )
            self.check_plot(
                i, k + 1, "kick", self.loss(c, 4, "kick") + self.loss(c, 6, "kick"), True
            )
            self.check_plot(
                i,
                k + 2,
                "error",
                self.errors(c, "lift", "time") + self.errors(c, "siip", "time"),
                True,
            )
        self.verify()
        self.assertEqual(len(self.trace.stops), sum(r["raw"] == "" for r in self.grades))

    def test_controls(self):
        self.begin("controls")
        for i, cases in enumerate(
            (
                ("low11b-1", None, "bzero", "bweak"),
                ("r11b", "z11b", "b40", "bhalf"),
                ("low11d-1", None, "dzero", "dweak"),
                ("r11d", "z11d", "d40", "dhalf"),
            )
        ):
            for k, w in enumerate((4, 6)):
                expected = []
                for style, c in zip(f.BASELINES, cases):
                    expected.extend(
                        (int(r["layer"]), float(r["maximum"]), style[0], 0, False, False)
                        for r in self.layers
                        if r["case"] == c and int(r["width"]) == w
                    )
                self.check_plot(i, k, "strong" if i % 2 else "weak", expected)
        self.verify()
        for n, c in enumerate(("bweak", "bhalf", "dweak", "dhalf", "bzero", "b40", "dzero", "d40")):
            y = 586 + 28 * n
            cost = next(t for t in self.times if t["case"] == c)
            stop = (
                min(
                    [
                        int(g["event"])
                        for g in self.grades
                        if g["case"] == c and g["status"] != "pass"
                    ]
                    + [30]
                )
                - 1
            )
            self.assertEqual(int(cost["through"]), stop)
            self.assertEqual(self.trace.labels[295, y], str(stop))
            self.assertEqual(self.trace.labels[422, y], str(max(0, stop - stop // 6)))
            for x, field in zip(
                [559, 683, 817, 941], ["lift_cpu", "lift_wall", "siip_cpu", "siip_wall"]
            ):
                method, resource = field.split("_")
                total = sum(
                    float(r[resource])
                    for r in self.grades
                    if r["case"] == c and r["method"] == method and int(r["event"]) <= stop
                )
                self.assertAlmostEqual(float(cost[field]), total, places=10)
                self.assertEqual(self.trace.labels[x, y], f"{float(cost[field]):.4g}")

    def test_outcomes(self):
        main = ("bweak", "bhalf", "dweak", "dhalf")
        for page, y, cases in [
            ("spatial", 744, main),
            ("central", 744, main),
            ("events", 747, ("bzero", "b40", "dzero", "d40")),
        ]:
            self.begin(page)
            for i, c in enumerate(cases):
                for j, m in enumerate(("lift", "siip")):
                    rows = [r for r in self.grades if r["case"] == c and r["method"] == m]
                    first = next((r for r in rows if r["status"] != "pass"), None)
                    peak = max(float(r["upper"]) for r in rows if r["raw"])
                    line = y + 20 + j * 21
                    expected = self.trace.labels[f.left(i), line]
                    if first:
                        self.assertTrue(expected.endswith(" at event " + first["event"]))
                        if first["raw"]:
                            self.assertTrue(expected.startswith(first["status"].capitalize()))
                    else:
                        self.assertEqual(expected, "Pass")
                    self.assertEqual(
                        self.trace.labels[f.left(i) + f.WIDTH - 4, line], f"{100 * peak:.4g}%"
                    )

    def test_axes(self):
        for axis in ("error", "weak", "strong", "kick"):
            values = f.ticks(axis)
            self.assertIn(0, values)
            positions = [f.scale(v, axis) for v in values]
            self.assertEqual(positions, sorted(set(positions)))
            self.assertLess(f.scale(-1e-13, axis), f.scale(0, axis))
