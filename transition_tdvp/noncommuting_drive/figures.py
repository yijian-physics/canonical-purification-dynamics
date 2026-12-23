"""Plot the recorded data only. Use python -m transition_tdvp.noncommuting_drive.figures."""

import argparse
import csv
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import reportlab
from PIL import Image
from pypdf import PdfReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from ..cmi_loss_views import figures as style
from ..cmi_loss_views.figures import (
    ALERT,
    DPI,
    FAINT,
    INK,
    LAYERS,
    LIMIT,
    METHOD_COLORS,
    RIGHT,
    RINGS,
    SUB,
    TEAL,
    WINDOWS,
    H,
    W,
    require,
)

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DRIVE_OUT", HERE / "data"))
PAGES = {
    "spatial": "Where does each sweep lose information?",
    "central": "The central pair and the moving maximum",
    "events": "Four kicks between five sweeps",
    "controls": "Control sweeps and matched solver costs",
}
MAIN = ("bweak", "bhalf", "dweak", "dhalf")
EXTRA = ("bzero", "b40", "dzero", "d40")
METHODS = ("lift", "siip")
LABELS = ("Adaptive lift", "Optimized S-II-P")
KICKS = (6, 12, 18, 24)
FIRST, GAP = 164, 42
WIDTH = (RIGHT - FIRST - 3 * GAP) / 4
TINT = "#F0F5F7"
PULSE = "#FFF0C8"
STYLES = [(c, "ring", r) for c, r in zip(LAYERS, RINGS[:-1])] + [(LAYERS[-1], "dot", 1.6)]
LOSS = [(WINDOWS[0], "ring", 4.5), (WINDOWS[1], "square", 2.4)]
SOLVERS = [(METHOD_COLORS[0], "ring", 4.5), (METHOD_COLORS[1], "square", 2.4)]
BASELINES = [
    (SUB, "ring", 6.0),
    ("#B65414", "ring", 4.6),
    ("#8355A3", "ring", 3.2),
    (TEAL, "dot", 2.1),
]


def left(i):
    return FIRST + (WIDTH + GAP) * i


def abscissa(col, x, timeline, space=False):
    lo, hi, pad = (-1, 29, 6) if timeline else (1, 6 if space else 5, 15)
    require(lo <= x <= hi, f"x outside panel {x}")
    return left(col) + pad + (x - lo) * (WIDTH - 2 * pad) / (hi - lo)


@dataclass(frozen=True)
class Point:
    x: int
    y: float
    radius: float = 0.0
    first: bool = False
    diagnostic: bool = False
    last: bool = False


class Tables:
    def __init__(self, folder):
        def rows(name, keys):
            with (folder / (name + ".csv")).open(newline="") as f:
                out = {}
                for r in csv.DictReader(f):
                    key = tuple(
                        int(r[k]) if k in ("event", "width", "layer") else r[k] for k in keys
                    )
                    require(key not in out, f"Duplicate in {name} {key}")
                    out[key] = r
                return out

        self.ref = rows("reference", ("case", "event"))
        self.layers = rows("layers", ("case", "width", "layer"))
        self.match = rows("matched", ("case",))
        self.grades = rows("events", ("case", "method", "event"))
        self.end, self.first = {}, {}
        for c in MAIN + EXTRA:
            for m in METHODS:
                path = {e: r for (a, b, e), r in self.grades.items() if (a, b) == (c, m)}
                ids = sorted(e for e in path if path[e]["raw"])
                require(ids and ids == list(range(-1, ids[-1] + 1)), f"Missing grades {c} {m}")
                self.end[c, m] = ids[-1]
                self.first[c, m] = min((e for e in path if path[e]["status"] != "pass"), default=30)

    def label(self, c):
        r = self.layers[c, 4, 1]
        p = float(r["p"])
        ptext = "0.000002" if p == 2e-6 else f"{p:g}"
        return f"V = {float(r['v']):g}      p = {ptext}"

    def loss(self, c, width, events, axis):
        for e in events:
            r = self.ref[c, e]
            x = {"space": int(r["j"]) // 2 + 1, "central": int(r["layer"]), "kick": e, "time": e}[
                axis
            ]
            yield Point(x, float(r[f"L{width}"]), float(r[f"e{width}"]))

    def maxima(self, c, width):
        for i in range(1, 6):
            yield Point(i, float(self.layers[c, width, i]["maximum"]))

    def error(self, c, m, events, axis):
        # A partial layer does not have a completed-layer peak.
        first = self.first[c, m]
        for e in events:
            if e > self.end[c, m]:
                break
            r = self.grades[c, m, e]
            if axis == "peak":
                value = max(float(self.grades[c, m, k]["upper"]) for k in range(-1, e + 1))
                yield Point(
                    KICKS.index(e) + 1 if e in KICKS else 5, 100 * value, diagnostic=e >= first
                )
            else:
                if axis == "time":
                    x = e
                elif axis == "central":
                    x = int(r["layer"])
                else:
                    x = 6 if r["op"] == "kick" else int(r["j"]) // 2 + 1
                yield Point(
                    x,
                    100 * float(r["raw"]),
                    first=e == first,
                    diagnostic=e > first,
                    last=e == self.end[c, m] < 29 and axis != "central",
                )

    def outcome(self, c, m):
        first, end = self.first[c, m], self.end[c, m]
        if first <= end:
            r = self.grades[c, m, first]
            result = r["status"].capitalize() + f" at event {first}"
        elif end < 29:
            cause = self.grades[c, m, end + 1]["status"]
            label = cause.capitalize() if cause in {"budget", "timeout", "rejected"} else "Stop"
            result = f"{label} at event {end + 1}"
        else:
            result = "Pass"
        peak = max(float(self.grades[c, m, e]["upper"]) for e in range(-1, end + 1))
        return result, f"{100 * peak:.4g}%"


def scale(value, axis):
    """Signed linear loss axes and one common asinh scale for percentage errors."""
    if axis == "error":

        def f(z):
            return math.asinh(z / 0.00002)

        ratio = (f(value) - f(-0.00003)) / (f(240) - f(-0.00003))
    elif axis == "kick":
        ratio = (value + 0.66) / 0.76
    else:
        high = 30e-6 if axis == "weak" else 0.4
        ratio = (value / high + 0.06) / 1.08
    require(0 <= ratio <= 1, f"Axis {axis} clips {value}")
    return ratio


def ticks(axis):
    if axis == "error":
        return [0, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100]
    if axis == "kick":
        return [-0.6, -0.4, -0.2, 0]
    if axis == "weak":
        return [0, 1e-5, 2e-5, 3e-5]
    return [0, 0.1, 0.2, 0.3, 0.4]


class Page(style.Page):
    """Reuse the original vector primitives, label-overlap checks and color scheme."""

    def __init__(self, pdf, data):
        super().__init__(pdf)
        self.data = data
        self.count = 0

    def heading(self, name):
        self.rect(34, 20, 21, 3, TEAL)
        self.text(64, 25, "CANONICAL PURIFICATION    /    INTERLAYER DRIVE", 10, TEAL, True)
        self.text(
            RIGHT,
            25,
            f"N = 11     /     t = ln 2                0{list(PAGES).index(name) + 1}    /    04",
            10.5,
            SUB,
            True,
            "right",
        )
        self.text(32, 58, PAGES[name], 26, INK, True)
        self.text(
            34,
            81,
            "Pulse U = exp(-iπV ZZI / 8) exp(-iπ YZY / 4)     •     Right factor first     •     Left edges 0, 2, 4, 6 after layers 1 to 4",
            12,
            SUB,
        )
        self.rect(34, 95, RIGHT - 34, 32, TINT)
        stopped = any(e < 29 for e in self.data.end.values())
        if name == "spatial":
            for i, sty in enumerate(STYLES):
                self.legend(49 + 103 * i, sty, f"Layer {i + 1}")
            if stopped:
                self.stop(582, 111)
                self.text(599, 115, "Last grade before stop", 10.3, INK, True)
            else:
                self.rect(573, 102, 21, 17, "#D7E3EA")
                self.text(602, 115, "Pair (4,6)", 10.5, INK, True)
        elif name == "controls":
            for x, sty, label in zip(
                [50, 285, 524, 816],
                BASELINES,
                [
                    "No drive, same p",
                    "On-site Rz(π/4), p = 0.5",
                    "Pulse, p = 0 or 0.4",
                    "Pulse, same p as heading",
                ],
            ):
                self.legend(x, sty, label)
            return
        else:
            for x, sty, label in zip(
                [47, 167, 291, 430], LOSS + SOLVERS, ["4 sites", "6 sites", "Lift", "S-II-P"]
            ):
                self.legend(x, sty, label)
            if name == "events":
                self.rect(540, 101, 18, 19, PULSE)
                self.text(566, 115, "Kick", 10.5, INK, True)
                if stopped:
                    self.stop(628, 111)
                    self.text(642, 115, "Last grade", 10.5, INK, True)
        self.cross(743, 111)
        self.text(
            758,
            115,
            "First miss"
            if all(
                self.data.grades[c, m, e]["status"] == "miss"
                for (c, m), e in self.data.first.items()
                if e <= self.data.end[c, m]
            )
            else "First nonpass",
            10.5,
            INK,
            True,
        )
        self.line(888, 111, 917, 111, SUB, 1.7, (4, 3))
        self.text(926, 115, "Later diagnostic", 10.5, INK, True)
        self.line(1068, 111, 1095, 111, ALERT, 1.35, (4, 3))
        self.text(1102, 115, "1%", 10.5, ALERT, True)

    def stop(self, x, y):
        self.pen(INK, 1.25)
        self.pdf.rect(x - 6.5, H - y - 6.5, 13, 13, fill=0)

    def legend(self, x, sty, label):
        self.line(x, 111, x + 24, 111, sty[0], 1.8)
        self.marker(x + 12, 111, *sty)
        self.text(x + 33, 115, label, 11, INK, True)

    def columns(self, keys, y, units="Loss"):
        for i, c in enumerate(keys):
            x = left(i) + WIDTH / 2
            self.text(x, y, self.data.label(c), 12, INK, True, "center")
            if units:
                unit = "µnats" if c.endswith(("weak", "zero")) else "nats"
                self.text(x, y + 15, f"{units} in {unit}", 10, SUB, False, "center")

    def panel(self, col, top, bottom, axis, names, series, space=False, timeline=False):
        a, b = left(col), left(col) + WIDTH
        height = bottom - top
        if col == 0:
            for i, s in enumerate(names):
                self.text(
                    34,
                    (top + bottom) / 2 + 4 + 16 * (i - (len(names) - 1) / 2),
                    s,
                    11 if i < 2 else 10,
                    SUB if i == 2 else INK,
                    i < 2,
                )

        def x_at(x):
            return abscissa(col, x, timeline, space)

        def y_at(y):
            return bottom - height * scale(y, axis)

        if space:
            self.rect(x_at(3) - 12, top, 24, height, "#E5EDF2")
            if axis == "error":
                self.rect(x_at(6) - 12, top, 24, height, PULSE)
            else:
                b = x_at(5) + 15
        if timeline:
            for e in KICKS:
                self.rect(x_at(e) - 3.4, top, 6.8, height, PULSE)
        for tick in ticks(axis):
            y = y_at(tick)
            threshold = (axis == "error" and tick == 1) or (axis == "strong" and tick == 0.1)
            colr = (ALERT if axis == "error" else LIMIT) if threshold else SUB
            if threshold:
                self.line(a, y, b, y, colr, 1.1, (4, 3) if axis == "error" else (1, 2.5))
            else:
                self.line(a, y, b, y, "#9EB1C0" if tick == 0 else FAINT)
            if col == 0 or axis in ("strong", "weak"):
                self.text(
                    a - 6,
                    y + 3.2,
                    f"{tick * 1e6 if axis == 'weak' else tick:g}",
                    9.4,
                    colr,
                    threshold,
                    "right",
                )
        marks, intervals, crosses, stops = [], [], set(), set()
        for style_line, values in series:
            color, symbol, radius = style_line
            prev = None
            if timeline and axis != "kick":
                radius = 2.25 if symbol == "ring" else 1.25
            for value in values:
                x, y = x_at(value.x), y_at(value.y)
                if prev and axis != "kick":
                    self.line(
                        *prev,
                        x,
                        y,
                        color,
                        1.35 if timeline else 1.7,
                        (3, 2.1) if value.diagnostic else (),
                    )
                prev = x, y
                marks.append((x, y, color, symbol, radius))
                if value.radius:
                    intervals.append(
                        (x, y_at(value.y - value.radius), y_at(value.y + value.radius), color)
                    )
                if value.first:
                    crosses.add((x, y))
                if value.last:
                    stops.add((x, y))
        for mark in marks:
            self.marker(*mark)
        for interval in intervals:
            self.interval(*interval)
        for stop in sorted(stops):
            self.stop(*stop)
        for cross in sorted(crosses):
            self.cross(*cross)
        self.count += len(marks)

    def axis_titles(self, y, title, labels, timeline=False, space=False):
        self.text(34, y, title, 11, INK, True)
        for i in range(4):
            for x, lab in labels:
                self.text(abscissa(i, x, timeline, space), y, lab, 10, INK, True, "center")

    def summary(self, y, keys):
        self.rect(34, y, RIGHT - 34, 54, TINT)
        for im, m in enumerate(METHODS):
            row_y = y + 20 + 21 * im
            self.text(44, row_y, LABELS[im], 10.5, INK, True)
            for i, c in enumerate(keys):
                result, peak = self.data.outcome(c, m)
                self.text(left(i), row_y, result, 10.5, TEAL if result == "Pass" else ALERT, True)
                self.text(left(i) + WIDTH - 4, row_y, peak, 10.5, INK, True, "right")

    def footer(self, *lines):
        self.line(34, 812, RIGHT, 812)
        for i, label in enumerate(lines):
            self.text(34, 832 + 20 * i, label, 10.8, INK if not i else SUB, i == 0)

    def spatial(self):
        self.columns(MAIN, 147)
        for i, c in enumerate(MAIN):
            for n, field in enumerate((4, 6, "lift", "siip")):
                loss = n < 2
                axis = ("weak" if i % 2 == 0 else "strong") if loss else "error"
                names = (
                    ("CMI loss", f"{field} sites")
                    if loss
                    else (
                        ("Adaptive", "lift", "raw error (%)")
                        if field == "lift"
                        else ("Optimized", "S-II-P", "raw error (%)")
                    )
                )
                series = []
                for layer, sty in enumerate(STYLES):
                    indices = range(6 * layer + 1, 6 * layer + 6 + int(not loss and layer < 4))
                    values = (
                        self.data.loss(c, field, indices, "space")
                        if loss
                        else self.data.error(c, field, indices, "space")
                    )
                    series.append((sty, values))
                self.panel(i, 178 + 136 * n, 298 + 136 * n, axis, names, series, space=True)
        self.axis_titles(
            724,
            "Bath pair / kick",
            [(j // 2 + 1, f"({j},{j + 2})") for j in range(0, 9, 2)] + [(6, "Kick")],
            space=True,
        )
        self.summary(744, MAIN)
        self.footer(
            "Each layer has five bath maps. The error rows also show the kick after layers 1 to 4. The table gives the outcome and guarded peak.",
            "CMI is conditional mutual information for the updated pair and exterior given the rest of the window. Gold dots mark 0.1 nats. Loss intervals fit inside markers.",
            "Raw error is 100 times the Frobenius distance to the principal root. Error axes use asinh. A pass requires every guarded upper bound below 1%.",
        )

    def central(self):
        self.columns(MAIN, 147)
        visits = (3, 9, 15, 21, 27)
        for i, c in enumerate(MAIN):
            loss_axis = "weak" if i % 2 == 0 else "strong"
            self.panel(
                i,
                178,
                286,
                loss_axis,
                ("CMI loss", "at (4,6)"),
                [(s, self.data.loss(c, w, visits, "central")) for s, w in zip(LOSS, (4, 6))],
            )
            self.panel(
                i,
                302,
                410,
                loss_axis,
                ("Maximum", "CMI loss", "any pair"),
                [(s, self.data.maxima(c, w)) for s, w in zip(LOSS, (4, 6))],
            )
            for iw, w in enumerate((4, 6)):
                y = 426 + 16 * iw
                if not i:
                    self.text(34, y, f"Peak j, {w} sites", 10.5, WINDOWS[iw], True)
                for layer in range(1, 6):
                    locations = self.data.layers[c, w, layer]["possible_j"].replace("|", "/")
                    self.text(
                        abscissa(i, layer, False), y, locations, 10.5, WINDOWS[iw], True, "center"
                    )
            self.panel(
                i,
                453,
                566,
                "error",
                ("Post-map", "error (%)", "at (4,6)"),
                [(s, self.data.error(c, m, visits, "central")) for s, m in zip(SOLVERS, METHODS)],
            )
            self.panel(
                i,
                584,
                706,
                "error",
                ("Guarded", "peak (%)", "to layer end"),
                [
                    (s, self.data.error(c, m, (*KICKS, 29), "peak"))
                    for s, m in zip(SOLVERS, METHODS)
                ],
            )
        self.axis_titles(
            724, "Layer / k", [(i, f"{i} / {k}") for i, k in enumerate((3, 8, 13, 18, 23), 1)]
        )
        self.summary(744, MAIN)
        self.footer(
            "Bath map k marks the central visit. Peak j lists all pairs (j, j+2) consistent with the largest loss within the observer uncertainty.",
            "The cumulative peak includes input, conversion and all events through the end of each layer, including its kick. The last layer ends at map 25.",
            "The table gives the outcome and the largest guarded error across graded events. Pages 1 and 3 mark the first unsuccessful event at its actual position.",
        )

    def events(self):
        for n, keys in enumerate((MAIN, EXTRA)):
            off = 329 * n
            self.columns(keys, 143 + off, units="Bath loss")
            for i, c in enumerate(keys):
                self.panel(
                    i,
                    164 + off,
                    215 + off,
                    "weak" if i % 2 == 0 else "strong",
                    ("Bath loss", "by pair"),
                    [
                        (s, self.data.loss(c, w, range(e, e + 5), "time"))
                        for s, w in zip(LOSS, (4, 6))
                        for e in (1, 7, 13, 19, 25)
                    ],
                    timeline=True,
                )
                self.panel(
                    i,
                    224 + off,
                    276 + off,
                    "kick",
                    ("Kick loss", "at (4,6)", "nats"),
                    [(s, self.data.loss(c, w, KICKS, "kick")) for s, w in zip(LOSS, (4, 6))],
                    timeline=True,
                )
                self.panel(
                    i,
                    286 + off,
                    389 + off,
                    "error",
                    ("Global", "raw error", "percent"),
                    [
                        (s, self.data.error(c, m, range(-1, 30), "time"))
                        for s, m in zip(SOLVERS, METHODS)
                    ],
                    timeline=True,
                )
            self.axis_titles(406 + off, "Event", [(e, str(e)) for e in (-1, *KICKS, 29)], True)
            if n == 0:
                self.line(34, 428, RIGHT, 428)
                self.text(
                    34, 451, "Controls    /    identity bath and partial mixing", 15, INK, True
                )
        self.summary(747, EXTRA)
        self.footer(
            "Event -1 is the common input and 0 is conversion. Gold bands mark kicks at events 6, 12, 18 and 24. All other positive IDs are bath maps.",
            "Each bath loss uses its own pair. Kick loss uses the central pair (4,6) in nats. Negative values indicate an increase in conditional mutual information.",
            "Error traces include every graded event. The table gives control outcomes and peak guarded errors. Primary outcomes appear on pages 1 and 2.",
        )

    def controls(self):
        self.columns(MAIN, 147)
        for i, c in enumerate(MAIN):
            spin = "11" + c[0]
            weak = i % 2 == 0
            comparisons = (
                ("low" + spin + "-1", None, c[0] + "zero", c)
                if weak
                else ("r" + spin, "z" + spin, c[0] + "40", c)
            )
            for k, w in enumerate((4, 6)):
                self.panel(
                    i,
                    177 + k * 123,
                    282 + k * 123,
                    "weak" if weak else "strong",
                    ("Maximum", "CMI loss", f"{w} sites"),
                    [
                        (s, self.data.maxima(path, w))
                        for s, path in zip(BASELINES, comparisons)
                        if path
                    ],
                )
        self.axis_titles(425, "Layer", [(i, i) for i in range(1, 6)])
        self.text(
            34,
            450,
            "Purple curves use the same kicks with p = 0 in the weak columns and p = 0.4 in the others. The Rz drive rotates every even site by π/4.",
            11,
            SUB,
        )
        self.line(34, 468, RIGHT, 468)
        self.text(34, 500, "Solver time over the common accurate prefix", 18, INK, True)
        self.text(RIGHT, 500, "Seconds, including conversion and kicks", 11, SUB, False, "right")
        self.rect(34, 516, RIGHT - 34, 48, TINT)
        columns = [
            (45, "v", "V"),
            (109, "p", "p"),
            (295, "through", "Last event"),
            (422, "maps", "Bath maps"),
            (559, "lift_cpu", "CPU"),
            (683, "lift_wall", "Wall"),
            (817, "siip_cpu", "CPU"),
            (941, "siip_wall", "Wall"),
            (1138, "group", "Trajectory"),
        ]
        for x, key, title in columns:
            self.text(x, 552, title, 11, INK, True, "left" if key in ("v", "p") else "right")
        for x, name, col in zip((587, 845), LABELS, METHOD_COLORS):
            self.text(x, 533, name, 11, col, True, "center")
        for index, c in enumerate(MAIN + EXTRA):
            y = 586 + 28 * index
            row = self.data.match[c,]
            e = int(row["through"])
            if index:
                self.line(34, y - 19, RIGHT, y - 19, FAINT, 1.2 if index == 4 else 0.5)
            values = {
                "v": f"{float(self.data.layers[c, 4, 1]['v']):g}",
                "p": "0.000002"
                if c.endswith("weak")
                else f"{float(self.data.layers[c, 4, 1]['p']):g}",
                "maps": int(self.data.ref[c, e]["k"]) if e > 0 else 0,
                "through": e,
                "group": "Primary" if index < 4 else "Control",
            }
            for x, key, _ in columns:
                val = values[key] if key in values else f"{float(row[key]):.4g}"
                self.text(
                    x,
                    y,
                    val,
                    11,
                    INK if key != "group" else SUB,
                    key == "through",
                    "left" if key in ("v", "p") else "right",
                )
        self.footer(
            "Each row stops at the last event for which both solvers have passed every grade. A short prefix can end before the first kick.",
            "The table covers the eight new trajectories only. Later diagnostics, reference evolution, preparation and grading are outside these matched times.",
            "Use the two timing pairs within each row. Different rows can cover different numbers of accurate updates.",
        )


def make_pdf(folder, data):
    folder.mkdir(parents=True, exist_ok=True)
    for name, f in (("Book", "Vera.ttf"), ("Bold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(Path(reportlab.__file__).parent / "fonts" / f)))
    pdf = Canvas(
        str(folder / "comparison.pdf"),
        pagesize=(W, H),
        invariant=1,
        initialFontName="Book",
        pageCompression=1,
    )
    pdf.setTitle("Noncommuting evolution between dissipative layers")
    pdf.setAuthor("Canonical purification dynamics")
    for name in PAGES:
        page = Page(pdf, data)
        page.heading(name)
        getattr(page, name)()
        print(name, page.count, "plotted points", flush=True)
        pdf.showPage()
    pdf.save()


def check_exports(folder):
    doc = PdfReader(folder / "comparison.pdf")
    require(len(doc.pages) == 4, "Page count")
    for source, (name, title) in zip(doc.pages, PAGES.items()):
        require(not source.images, "Embedded image in vector PDF")
        require(
            (float(source.mediabox.width), float(source.mediabox.height)) == (W, H),
            "PDF dimensions",
        )
        labels = source.extract_text()
        require(
            all(
                s in labels
                for s in [title, "N = 11", "t = ln 2", "Pulse U", "V = 0.5", "p = 0.000002"]
            ),
            "Page labels",
        )
        require(
            all(
                font.get_object()["/FontDescriptor"]["/FontFile2"].get_data()
                for font in source["/Resources"]["/Font"].values()
            ),
            "Unembedded font",
        )
        with Image.open(folder / (name + ".png")) as img:
            require(
                img.size == (W * DPI // 72, H * DPI // 72) and abs(img.info["dpi"][0] - DPI) < 0.1,
                "PNG dimensions or resolution",
            )
            img.verify()


def export(folder, data):
    make_pdf(folder, data)
    for i, name in enumerate(PAGES, 1):
        subprocess.run(
            [
                "pdftoppm",
                "-f",
                str(i),
                "-l",
                str(i),
                "-singlefile",
                "-r",
                str(DPI),
                "-png",
                str(folder / "comparison.pdf"),
                str(folder / name),
            ],
            check=True,
        )
    check_exports(folder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, default=HERE / "figures")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = Tables(args.data)
    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            export(Path(tmp), data)
            for item in Path(tmp).iterdir():
                require(
                    item.read_bytes() == (args.output / item.name).read_bytes(),
                    "Export changed " + item.name,
                )
    else:
        export(args.output, data)
    print("Verified four vector pages and four 320 dpi PNGs")


if __name__ == "__main__":
    main()
