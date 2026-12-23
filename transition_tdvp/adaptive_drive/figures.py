"""Render two vector pages directly from measured CPU costs and guarded grades."""

import argparse
import csv
import math
import os
import subprocess
import tempfile
from pathlib import Path

import reportlab
from PIL import Image
from pypdf import PdfReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from ..cmi_loss_views.figures import (
    ALERT,
    DPI,
    FAINT,
    INK,
    METHOD_COLORS,
    RIGHT,
    SUB,
    TEAL,
    H,
    W,
    require,
)
from ..cmi_loss_views.figures import Page as BasePage

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("AD_OUT", HERE / "data"))
ARCHIVE = HERE.parent / "noncommuting_drive/data"
CASES = ("bweak", "bhalf", "dweak", "dhalf")
METHODS = ("lift", "siip")
LIFT, SIIP = METHOD_COLORS
OLD = "#725198"
TINT = "#F0F5F7"
TICKS = (6, 12, 18, 24)
GOLD = "#FFF0C8"
STYLES = {"lift": (LIFT, "ring", 3.9), "siip": (SIIP, "square", 2.6), "prior": (OLD, "dot", 2.4)}
PAGES = {
    "costs": "What does 1% accuracy cost?",
    "trajectory": "Adaptive bonds keep the interacting weak run below 1%",
}
FIRST = 84
WIDTH = 245
PITCH = 275
TOP, BOTTOM = 202, 463
STOP = 501


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def percent(x):
    return f"{100 * float(x):.4g}%"


def scale(x, low, high):
    require(low <= x <= high, f"Value {x} outside logarithmic axis")
    return math.log(x / low) / math.log(high / low)


def passed(r):
    return r["passed"] == "True"


def cpu(r):
    return float(r["cpu"])


def policy(r):
    k = r["policy"]
    return f"{int(k[4:]) / 1e6:g}" if k.startswith("tail") else k


class Tables:
    def __init__(self, folder):
        self.summary = rows(folder / "summary.csv")
        self.events = rows(folder / "events.csv")
        self.old = rows(ARCHIVE / "events.csv")
        self.floors = rows(folder / "floors.csv")
        self.tails = rows(ARCHIVE / "tails.csv")
        self.best = {}
        for c in CASES:
            for m in METHODS:
                complete = [x for x in self.group(c, m) if passed(x)]
                self.best[c, m] = min(complete, key=cpu, default=None)

    def group(self, c, m):
        return [r for r in self.summary if r["case"] == c and r["method"] == m]

    def history(self, series):
        if series == "prior":
            seq = [x for x in self.old if x["case"] == "dweak" and x["method"] == "lift"]
        else:
            name = "tail1500" if series == "lift" else self.best["dweak", "siip"]["policy"]
            seq = [x for x in self.events if x["case"] == "dweak" and x["policy"] == name]
        trace = {int(r["event"]): r for r in seq}
        require(set(trace) == set(range(-1, 30)), "Trace is incomplete")
        return trace

    def bound(self, c):
        return min(float(x["lower"]) for x in self.floors if x["case"] == c and x["event"] == "3")


def cost_x(i, value):
    return FIRST + i * PITCH + WIDTH * scale(value, 0.021, 2000)


def cost_y(value):
    return BOTTOM - (BOTTOM - TOP) * scale(value, 0.03, 150)


def time_x(event):
    return 116 + (event + 1) * 33.8


def time_y(field, value):
    if field == "upper":
        return 350 - 163 * scale(value, 0.0008, 22)
    require(0 <= value <= 560, "Bond axis too short")
    return 545 - 149 * math.sqrt(value / 560)


class Page(BasePage):
    def __init__(self, pdf, data):
        super().__init__(pdf)
        self.data = data

    def heading(self, name):
        self.rect(34, 21, 19, 3, TEAL)
        self.text(61, 26, "CANONICAL PURIFICATION    /    ADAPTIVE BOND DIMENSIONS", 10, TEAL, True)
        self.text(
            RIGHT,
            26,
            "N = 11     /     t = ln 2             0"
            + str(list(PAGES).index(name) + 1)
            + "   /   02",
            10.5,
            SUB,
            True,
            "right",
        )
        self.text(33, 60, PAGES[name], 26, INK, True)
        self.rect(34, 100, RIGHT - 34, 32, TINT)

    def key(self, x, series, label):
        color, kind, size = STYLES[series]
        self.marker(x, 116, color, kind, size)
        self.text(x + 13, 120, label, 11, INK, True)

    def threshold(self, x):
        self.line(x - 8, 116, x + 19, 116, ALERT, 1.35, (4, 3))
        self.text(x + 28, 120, "1% limit", 11, INK, True)

    def band(self, x, y, w, headings):
        self.rect(x, y - 18, w, 28, TINT)
        for pos, label, align in headings:
            self.text(pos, y, label, 11, SUB, True, align)

    def cost_panel(self, i, c):
        left = FIRST + i * PITCH
        end = left + WIDTH
        v = "0" if i < 2 else "0.5"
        p = "0.000002" if i % 2 == 0 else "0.5"
        self.text((left + end) / 2, 156, f"V = {v}      p = {p}", 13, INK, True, "center")
        self.text(
            (left + end) / 2,
            176,
            "Small CMI loss" if i % 2 == 0 else "Repeated large loss",
            11,
            TEAL if i % 2 == 0 else OLD,
            True,
            "center",
        )
        self.rect(left, cost_y(1), WIDTH, BOTTOM - cost_y(1), "#EFF8F4")
        for tick in [0.1, 1, 10, 100, 1000]:
            x = cost_x(i, tick)
            self.line(x, TOP, x, BOTTOM)
            self.text(x, 482, f"{tick:g}", 10, SUB, False, "center")
        for tick in [0.05, 0.1, 0.3, 1, 3, 10, 30, 100]:
            y = cost_y(tick)
            if tick == 1:
                self.line(left, y, end, y, ALERT, 1, (4, 3))
            else:
                self.line(left, y, end, y)
            if i == 0:
                self.text(
                    left - 10,
                    y + 3.5,
                    f"{tick:g}%",
                    10,
                    ALERT if tick == 1 else SUB,
                    tick == 1,
                    "right",
                )
        self.rect(left, STOP - 8, WIDTH, 16, TINT)
        if i == 0:
            self.text(left - 10, STOP + 3.5, "Stopped", 10, SUB, False, "right")
        for m in METHODS:
            best = self.data.best[c, m]
            candidates = self.data.group(c, m)
            for r in candidates:
                x = cost_x(i, cpu(r))
                if r["stop"] == "complete":
                    y = cost_y(100 * float(r["guarded_peak"]))
                    if r is best:
                        self.marker(x, y, TEAL, "ring", 7.3)
                    self.marker(x, y, *STYLES[m])
                else:
                    self.cross(x, STOP)
        tally = []
        for m in METHODS:
            group = self.data.group(c, m)
            tally.append(f"{sum(map(passed, group))} / {len(group)}")
        self.text(
            (left + end) / 2,
            532,
            f"Lift   {tally[0]}         S-II-P   {tally[1]}",
            11,
            INK,
            True,
            "center",
        )

    def costs(self):
        self.heading("costs")
        self.text(
            34,
            84,
            "Peak guarded error versus CPU seconds, both on log scales. Each run uses the same kick tolerance of 0.001.",
            13,
            SUB,
        )
        self.key(53, "lift", "Adaptive lift")
        self.key(239, "siip", "S-II-P")
        self.marker(389, 116, TEAL, "ring", 7.3)
        self.text(407, 120, "Lowest passing CPU per method", 11, INK, True)
        self.cross(716, 116)
        self.text(731, 120, "Stopped before completion", 11, INK, True)
        self.threshold(1036)
        for i, c in enumerate(CASES):
            self.cost_panel(i, c)
        self.text(34, 532, "Passes", 10, SUB, True)
        self.line(34, 550, RIGHT, 550)
        self.text(34, 580, "Lowest measured cost for a passing trajectory", 18, INK, True)
        self.text(RIGHT, 579, "A dash means no tested setting passed.", 11, SUB, False, "right")
        columns = [
            (45, "V", "left"),
            (160, "Bath p", "right"),
            (278, "Lift budget", "right"),
            (405, "Lift CPU (s)", "right"),
            (510, "Lift peak", "right"),
            (676, "S-II-P policy", "right"),
            (807, "S-II-P CPU (s)", "right"),
            (939, "S-II-P peak", "right"),
            (1141, "S-II-P / lift CPU", "right"),
        ]
        self.band(34, 615, RIGHT - 34, columns)
        for i, c in enumerate(CASES):
            y = 648 + 32 * i
            a, b = (self.data.best[c, m] for m in METHODS)
            cells = ["0" if i < 2 else "0.5", "0.000002" if i % 2 == 0 else "0.5"]
            for r in (a, b):
                cells.extend(
                    [policy(r), f"{cpu(r):.4g}", percent(r["guarded_peak"])] if r else ["–"] * 3
                )
            cells.append(f"{cpu(b) / cpu(a):.4g}×" if a and b else "–")
            for k, ((x, _, align), label) in enumerate(zip(columns, cells)):
                color = (
                    TEAL if k == 8 else LIFT if k in (2, 3, 4) else SIIP if k in (5, 6, 7) else INK
                )
                self.text(x, y, label, 12, color, k in (3, 6, 8), align)
            self.line(34, y + 12, RIGHT, y + 12)
        self.text(34, 782, "A six-site support limit at large loss", 14, INK, True)
        bounds = [self.data.bound(c) for c in ("bhalf", "dhalf")]
        self.text(
            34,
            804,
            f"At bath map 3 with p = 0.5, the best single unitary over all six-site windows covering the pair incurs about {100 * bounds[0]:.2f}% (V = 0) or {100 * bounds[1]:.2f}% (V = 0.5).",
            11.5,
            INK,
        )
        self.text(
            34,
            824,
            "This bound uses the exact incoming root, before compression. Even 1% prior error and 1.21% split displacement cannot close the gap.",
            11.5,
            INK,
        )
        self.line(34, 841, RIGHT, 841)
        self.text(
            34,
            862,
            "A pass requires all 29 events, input and conversion below 1% in guarded Frobenius error. Similar timings and errors produce overlapping marks.",
            11,
            SUB,
        )
        self.text(
            34,
            882,
            "CPU includes conversion, attempted updates and compression. Passing times are medians of three runs. Other settings have one measurement.",
            11,
            SUB,
        )

    def time_panel(self, field, top, bottom, ticks):
        for e in TICKS:
            self.rect(time_x(e) - 11, top, 22, bottom - top, GOLD)
        for tick in ticks:
            y = time_y(field, tick)
            special = field == "upper" and tick == 1
            color = ALERT if special else SUB
            self.text(
                91,
                y + 3.5,
                f"{tick:g}" + ("%" if field == "upper" else ""),
                10.5,
                color,
                special,
                "right",
            )
            self.line(
                103,
                y,
                RIGHT,
                y,
                ALERT if special else FAINT,
                1 if special else 0.65,
                (4, 3) if special else (),
            )
        for series in ("prior", "lift", "siip"):
            trace = self.data.history(series)
            color, kind, radius = STYLES[series]
            prev = None
            for e in range(-1, 30):
                value = float(trace[e][field]) * (100 if field == "upper" else 1)
                x, y = time_x(e), time_y(field, value)
                if prev:
                    self.line(*prev, x, y, color, 1.6, (4, 3) if series == "prior" else ())
                self.marker(x, y, color, kind, radius)
                prev = (x, y)
        if field == "bond":
            for e in (-1, 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29):
                self.text(time_x(e), 565, str(e), 10.5, INK, e in TICKS, "center")
            self.text(34, 565, "Event", 11, SUB, True)

    def trajectory(self):
        self.heading("trajectory")
        self.text(
            34,
            84,
            "V = 0.5      p = 0.000002       •       The adaptive lift and S-II-P use a common kick tolerance of 0.001. The archived lift capped each split at 32.",
            12,
            SUB,
        )
        self.key(53, "prior", "Archived lift")
        self.key(230, "lift", "Adaptive lift, budget 0.0015")
        winner = self.data.best["dweak", "siip"]
        self.key(510, "siip", "S-II-P, " + policy(winner))
        self.rect(763, 109, 17, 14, GOLD)
        self.text(791, 120, "Coherent kick", 11, INK, True)
        self.threshold(1036)
        self.text(34, 166, "Guarded global error", 16, INK, True)
        self.text(
            RIGHT,
            165,
            "Log scale    /    Event -1 is the input, event 0 is conversion.",
            11,
            SUB,
            False,
            "right",
        )
        self.time_panel("upper", 187, 350, [0.001, 0.01, 0.1, 1, 10])
        self.text(34, 379, "Largest stored bond", 16, INK, True)
        self.text(
            RIGHT,
            378,
            "Square-root scale    /    A local split leaves untouched bonds unchanged.",
            11,
            SUB,
            False,
            "right",
        )
        self.time_panel("bond", 396, 545, [0, 16, 32, 64, 128, 256, 512])
        self.line(34, 584, RIGHT, 584)
        self.text(34, 613, "Bath truncation budget for the adaptive lift", 16, INK, True)
        columns = [
            (47, "Budget", "left"),
            (231, "CPU (s)", "right"),
            (347, "Wall (s)", "right"),
            (462, "Peak bond", "right"),
            (578, "Peak error", "right"),
            (673, "Result", "right"),
        ]
        self.band(34, 647, 656, columns)
        ladder = sorted(self.data.group("dweak", "lift"), key=lambda r: float(policy(r)))
        for i, r in enumerate(ladder):
            y = 678 + 25 * i
            values = [
                policy(r),
                f"{cpu(r):.4g}",
                f"{float(r['wall']):.4g}",
                r["peak_bond"],
                percent(r["guarded_peak"]),
                "Pass" if passed(r) else "Miss" if r["stop"] == "complete" else "Stop",
            ]
            for k, ((x, _, align), val) in enumerate(zip(columns, values)):
                color = (TEAL if passed(r) else ALERT) if k == 5 else INK
                self.text(x, y, val, 11.5, color, k == 5 or r["policy"] == "tail1500", align)
            self.line(34, y + 9, 690, y + 9)
        prior = self.data.history("prior")
        lift = self.data.history("lift")
        tail = next(
            r
            for r in self.data.tails
            if r["case"] == "dweak" and r["event"] == "12" and r["cut"] == "3"
        )
        self.rect(724, 603, 430, 233, TINT)
        self.text(746, 637, "Kick 2   /   event 12", 16, INK, True)
        self.text(
            746,
            672,
            f"Archived lift     {percent(prior[11]['upper'])}   to   {percent(prior[12]['upper'])}",
            12,
            OLD,
            True,
        )
        self.text(
            746,
            696,
            f"Adaptive lift     {percent(lift[11]['upper'])}   to   {percent(lift[12]['upper'])}",
            12,
            LIFT,
            True,
        )
        self.text(
            746,
            720,
            f"Largest adaptive bond     {lift[11]['bond']}   to   {lift[12]['bond']}",
            12,
            INK,
            True,
        )
        self.line(746, 741, 1132, 741)
        for k, label in enumerate(
            [
                "Across the cut after site 2, the exact root needs",
                f"at least {tail['rank_1pct']} Schmidt values to reach 1% error.",
                f"The best rank-32 error there is {percent(tail['tail32'])}.",
            ]
        ):
            self.text(746, 766 + 22 * k, label, 12, SUB)
        self.text(
            34,
            860,
            "The lift selects the smallest bond whose discarded squared Schmidt weight fits the per-cut share of the squared budget.",
            11,
            SUB,
        )
        self.text(
            34,
            881,
            "The chart follows the 0.0015 setting to show its accuracy margin. Peak bond in the table covers the 29 physical events after conversion.",
            11,
            SUB,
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
    pdf.setTitle("Bond adaptation and the cost of 1% purification accuracy")
    pdf.setAuthor("Canonical purification dynamics")
    for name in PAGES:
        page = Page(pdf, data)
        getattr(page, name)()
        pdf.showPage()
    pdf.save()


def export(folder, data):
    make_pdf(folder, data)
    path = folder / "comparison.pdf"
    doc = PdfReader(path)
    require(len(doc.pages) == 2, "Incorrect page count")
    for i, (name, title) in enumerate(PAGES.items(), 1):
        src = doc.pages[i - 1]
        require(not src.images and title in src.extract_text(), "Invalid vector page")
        require(
            all(
                x.get_object()["/FontDescriptor"]["/FontFile2"].get_data()
                for x in src["/Resources"]["/Font"].values()
            ),
            "Unembedded font",
        )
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
                str(path),
                str(folder / name),
            ],
            check=True,
        )
        with Image.open(folder / (name + ".png")) as img:
            require(
                img.size == (W * DPI // 72, H * DPI // 72) and abs(img.info["dpi"][0] - DPI) < 0.1,
                "Incorrect PNG resolution",
            )
            img.verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=HERE / "figures")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = Tables(args.data)
    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            export(Path(tmp), data)
            for p in Path(tmp).iterdir():
                require(
                    p.read_bytes() == (args.output / p.name).read_bytes(),
                    "Rendering changed " + p.name,
                )
    else:
        export(args.output, data)
    print("Verified two vector pages and two 320 dpi PNGs")


if __name__ == "__main__":
    main()
