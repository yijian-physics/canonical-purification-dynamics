"""Vector small multiples. Every mark uses recorded coordinates, never jittered."""

import math
from pathlib import Path
import subprocess

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from pypdf import PdfReader
from PIL import Image

from .measurements import ORIGINAL, FIXED, METHODS, SMALL, LARGE, require

PAGES = (
    ("original_spatial", ORIGINAL, False),
    ("original_central", ORIGINAL, True),
    ("fixed_spatial", FIXED, False),
    ("fixed_central", FIXED, True),
)
TITLE = "CMI loss and global purification error"
W, H, DPI = 1188, 900, 320
LEFT, RIGHT, GAP = 160, W - 34, 20
WIDTH = (RIGHT - LEFT - 3 * GAP) / 4
INK, SUB, FAINT = "#142E40", "#425E70", "#D9E3EA"
TEAL, ALERT, LIMIT = "#007568", "#B42B42", "#877236"
LAYERS = ("#214980", "#008579", "#D38B12", "#78479A", "#C54C25")
RINGS = (6.6, 5.3, 4.0, 2.7, 1.5)
WINDOWS = ("#57449D", "#028372")
METHOD_COLORS = ("#BD5313", "#17639C")
BANDS = {"middle": "Intermediate", "small": "Small", "large": "Large", "uncertain": "Ambiguous"}
BAND_COLORS = {"middle": "#655591", "small": TEAL, "large": "#A14F19", "uncertain": SUB}
# asinh width, lower bound, upper bound, tick locations. Error units are percent.
AXES = {
    "loss": (1e-7, -1.5e-7, 0.8, (0, 1e-6, SMALL, 0.01, LARGE)),
    "local": (0.001, -0.0012, 90, (0, 0.01, 0.1, 1, 10)),
    "seed": (1e-5, -1.3e-5, 3, (0, 0.0001, 0.001, 0.01, 0.1, 1)),
    "both": (2e-5, -2.5e-5, 95, (0, 0.0001, 0.001, 0.01, 0.1, 1, 10)),
}


def scale(axis, value):
    s, lo, hi, _ = AXES[axis]
    require(lo <= value <= hi, f"{axis} clips {value}")
    a, b = math.asinh(lo / s), math.asinh(hi / s)
    return (math.asinh(value / s) - a) / (b - a)


def x_at(left, position):
    require(1 <= position <= 5, "Unexpected x coordinate")
    return left + 18 + (position - 1) * (WIDTH - 36) / 4


def bounds(central):
    top, bottom, gap = 206, 732, 18
    rows = 3 if central else 4
    h = (bottom - top - (rows - 1) * gap) / rows
    return [(top + i * (h + gap), top + i * (h + gap) + h) for i in range(rows)]


def rate(percent):
    return f"{percent:.4g}%"


class Page:
    """Coordinates in points with y measured from the top of the sheet."""

    def __init__(self, pdf):
        self.pdf = pdf
        self.points = set()
        self.misses = set()
        self.boxes = []

    def text(self, x, y, value, size=11, color=INK, bold=False, align="left"):
        value = str(value)
        font = "Bold" if bold else "Book"
        width = pdfmetrics.stringWidth(value, font, size)
        x -= width * {"right": 1, "center": 0.5, "left": 0}[align]
        box = (x, y - 0.78 * size, x + width, y + 0.19 * size, value)
        require(x >= 0 and x + width <= W and y >= size and y < H - 2, f"Clipped label {value}")
        for a, b, c, d, t in self.boxes:
            require(
                min(box[2], c) - max(x, a) < 0.5 or min(box[3], d) - max(box[1], b) < 0.5,
                f"Labels overlap: {value!r} and {t!r}",
            )
        self.boxes.append(box)
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setFont(font, size)
        self.pdf.drawString(x, H - y, value)

    def rect(self, x, y, w, h, color):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def pen(self, col, width, dash=()):
        self.pdf.setStrokeColor(HexColor(col))
        self.pdf.setLineWidth(width)
        self.pdf.setLineCap(1)
        self.pdf.setDash(list(dash))

    def line(self, x, y, a, b, color=FAINT, width=0.65, dash=()):
        self.pen(color, width, dash)
        self.pdf.line(x, H - y, a, H - b)

    def marker(self, x, y, color, kind, r):
        self.pen(color, 1.07 if kind == "ring" else 1.55)
        self.pdf.setFillColor(HexColor(color if kind in ("dot", "square") else "#FFFFFF"))
        if kind == "square":
            self.pdf.rect(x - r, H - y - r, 2 * r, 2 * r, stroke=0, fill=1)
        else:
            self.pdf.circle(x, H - y, r, stroke=int(kind != "dot"), fill=1)

    def cross(self, x, y):
        for col, width in (("#FFFFFF", 4.1), (ALERT, 2.6)):
            for sign in (-1, 1):
                self.line(x - 5.3, y - sign * 5.3, x + 5.3, y + sign * 5.3, col, width)

    def interval(self, x, a, b, color):
        self.line(x, a, x, b, color, 0.9)
        for t in (a, b):
            self.line(x - 3, t, x + 3, t, color, 0.9)

    def header(self, number, central, fixed):
        group = "FIXED PREPARATION TIME" if fixed else "ORIGINAL PROBABILITIES"
        self.rect(34, 21, 19, 3, TEAL)
        self.text(61, 26, "CANONICAL PURIFICATION    /    " + group, 10, TEAL, True)
        self.text(RIGHT, 26, f"{number:02d}   /   04", 10.5, SUB, True, "right")
        if central:
            title = "Five visits to the central pair (4,6)"
            description = (
                "Rows 1 and 2 sample maps 3, 8, 13, 18 and 23. Row 3 includes every event "
                "through maps 5, 10, 15, 20 and 25."
            )
        else:
            title = "Spatial profiles within each sweep"
            description = (
                "Each layer visits five pairs from left to right. The points are successive "
                "updates of one evolving state. Shading marks the central pair."
            )
        self.text(32, 59, title, 26, INK, True)
        self.text(34, 83, description, 13, SUB)
        self.rect(34, 98, RIGHT - 34, 32, "#F0F5F7")
        if central:
            for x, col, kind, label in [
                (53, WINDOWS[0], "ring", "4-site loss"),
                (200, WINDOWS[1], "square", "6-site loss"),
                (356, METHOD_COLORS[0], "ring", "Adaptive lift"),
                (523, METHOD_COLORS[1], "square", "Optimized S-II-P"),
            ]:
                self.line(x, 114, x + 26, 114, col, 1.8)
                self.marker(x + 13, 114, col, kind, 4.3 if kind == "ring" else 2.6)
                self.text(x + 34, 118, label, 11.5, INK, True)
        else:
            for i, (color, r) in enumerate(zip(LAYERS, RINGS)):
                x = 54 + 107 * i
                self.line(x, 114, x + 25, 114, color, 1.7)
                self.marker(x + 12.5, 114, color, "dot" if i == 4 else "ring", max(r, 2.5))
                self.text(x + 34, 118, f"Layer {i + 1}", 11, INK, True)
            self.cross(612, 114)
            self.text(628, 118, "First miss", 11, INK, True)
        self.line(766, 114, 795, 114, SUB, 1.85, (4, 3))
        self.text(802, 118, "Error after first miss", 11, SUB)
        self.interval(985, 107, 121, SUB)
        self.text(996, 118, "CMI uncertainty", 11, SUB)

    def column(self, left, p):
        x = left + WIDTH / 2
        t = "0.01" if p["t"] == 0.01 else "ln 2"
        q = f"{p['planned_q']:.10f}".rstrip("0")
        self.text(x, 151, f"N = {p['n']}     V = {p['v']:g}     t = {t}", 12, INK, True, "center")
        self.text(x, 169, f"p = q = {q}", 12, INK, True, "center")
        a, b = p["band4"], p["band6"]
        tag = f"{BANDS[a]} loss" if a == b else f"4 sites {BANDS[a]}, 6 sites {BANDS[b]}"
        self.text(x, 187, f"{p['run']}   /   {tag}", 10.5, BAND_COLORS[a], True, "center")

    def axes(self, left, top, bottom, axis, names, central):
        if not central:
            self.rect(left + WIDTH / 2 - 15, top, 30, bottom - top, "#F2F6F8")
        if left == LEFT:
            for i, s in enumerate(names):
                self.text(
                    34,
                    (top + bottom) / 2 - 11 + 16 * i,
                    s,
                    11.5 if i != 2 else 10.5,
                    INK if i != 2 else SUB,
                    i != 2,
                )

        def ordinate(value):
            return bottom - (bottom - top) * scale(axis, value)

        for tick in AXES[axis][-1]:
            y = ordinate(tick)
            is_loss = axis == "loss"
            threshold = tick in (SMALL, LARGE) if is_loss else tick == 1
            color = (LIMIT if is_loss else ALERT) if threshold else SUB
            if threshold:
                self.line(left, y, left + WIDTH, y, color, 1, (1.1, 2.4) if is_loss else (4, 3))
            else:
                self.line(left, y, left + WIDTH, y, "#A7B9C4" if tick == 0 else FAINT)
            if left == LEFT:
                label = "0.000001" if tick == 1e-6 else f"{tick:g}"
                self.text(150, y + 3.4, label, 9.6, color, threshold, "right")
        return ordinate

    def series(self, key, left, ordinate, curves, central):
        """Plot line segments first to keep coincidence markers and error bars visible."""
        marks, intervals, crosses, stops = [], [], [], []
        for rows, field, color, symbol, radius, error, diagnostic, first, stop in curves:
            previous = None
            for r in rows:
                ix = r["layer" if central else "index"]
                x, y = x_at(left, ix), ordinate(r[field])
                identity = (key, r["event"], field)
                require(identity not in self.points, f"Duplicate mark {identity}")
                self.points.add(identity)
                if previous is not None:
                    dash = (4.5, 3.1) if diagnostic and r[diagnostic] else ()
                    self.line(*previous, x, y, color, 1.85 if central else 1.52, dash)
                previous = x, y
                marks.append((x, y, color, symbol, radius))
                if error:
                    intervals.append(
                        (x, ordinate(r[field] - r[error]), ordinate(r[field] + r[error]), color)
                    )
                if first and r[first]:
                    self.misses.add(identity)
                    crosses.append((x, y))
                if stop and r["event"] == stop:
                    stops.append((x, y))
        for args in marks:
            self.marker(*args)
        for args in intervals:
            self.interval(*args)
        for x, y in crosses:
            self.cross(x, y)
        for x, y in stops:
            self.pen(INK, 1.4)
            self.pdf.rect(x - 7, H - y - 7, 14, 14, fill=0)

    def bottom(self, keys, paths, central):
        self.text(34, 752, "Layer" if central else "Updated pair", 11, INK, True)
        self.rect(34, 773, RIGHT - 34, 57, "#F2F6F8")
        for i, m in enumerate(METHODS):
            self.text(
                44,
                795 + 22 * i,
                ["Adaptive lift", "Optimized S-II-P"][i],
                11,
                METHOD_COLORS[i] if central else INK,
                True,
            )
        for col, key in enumerate(keys):
            left = LEFT + col * (WIDTH + GAP)
            for ix in range(1, 6):
                label = ix if central else f"({2 * ix - 2},{2 * ix})"
                self.text(x_at(left, ix), 752, label, 11, INK, True, "center")
            for i, m in enumerate(METHODS):
                p = paths[key, m]
                y = 795 + 22 * i
                status = p["status"]
                if p["first"] != "":
                    why = "Miss" if p["first"] == p["miss"] else "Uncertain"
                    j = p["first_j"]
                    event = f"({j},{j + 2})" if j >= 0 else p["first_op"]
                    label = f"{why}   L{p['first_layer']}   {event}   k={p['first']}"
                elif status == "pass":
                    label = "Pass   25/25"
                else:
                    label = f"Stop at event {p['graded']}"
                self.text(left + 6, y, label, 10.5, TEAL if status == "pass" else ALERT, True)
                self.text(left + WIDTH - 6, y, rate(100 * p["guarded"]), 10.5, INK, True, "right")
        note = (
            "Each first miss occurs at (2,4), one update before the central sample."
            if central
            else "Nested circles show coincident layers. Each point uses the recorded pair and value."
        )
        self.text(
            34,
            852,
            "The table shows the first miss or pass count and the peak guarded error. " + note,
            10.7,
            INK,
        )
        self.text(
            34,
            874,
            "Asinh axes preserve zero. Dotted lines mark 0.0001 and 0.1 nats. The red line marks 1%. "
            "CMI intervals can be smaller than the symbols.",
            10.7,
            SUB,
        )


def spatial_curves(rows, paths, field):
    loss = field in ("L4", "L6")
    for i, c in enumerate(LAYERS):
        samples = [r for r in rows if r["layer"] == i + 1]
        method = field.split("_")[0]
        stop = None if loss or paths[method]["complete"] else paths[method]["graded"]
        yield (
            samples,
            field,
            c,
            "ring" if i < 4 else "dot",
            RINGS[i],
            "e" + field[1] if loss else None,
            None if loss else method + "_diagnostic",
            None if loss else method + "_first",
            stop,
        )


def central_curves(rows, paths, field):
    for i, method in enumerate(METHODS):
        first = error = diagnostic = stop = None
        if field == "loss":
            col, error = ("L4", "e4") if not i else ("L6", "e6")
            color = WINDOWS[i]
        else:
            color = METHOD_COLORS[i]
            is_end = field == "worst"
            col = method + ("_end_worst_pct" if is_end else "_raw_pct")
            diagnostic = method + ("_end_diagnostic" if is_end else "_diagnostic")
            if not is_end:
                first = method + "_first"
            if not paths[method]["complete"]:
                stop = paths[method]["graded"]
        samples = [r for r in rows if col in r]
        yield (
            samples,
            col,
            color,
            "square" if i else "ring",
            2.55 if i else 4.7,
            error,
            diagnostic,
            first,
            stop,
        )


def render(pdf, data, keys, central, number):
    paths = {(r["run"], r["method"]): r for r in data["paths"]}
    page = Page(pdf)
    page.header(number, central, keys == FIXED)
    if central:
        specs = [
            ("loss", "loss", ("CMI loss", "at (4,6)", "nats")),
            ("raw", "both", ("Post-map", "error (%)", "at (4,6)")),
            ("worst", "both", ("Guarded", "peak (%)", "to layer end")),
        ]
    else:
        specs = [
            ("L4", "loss", ("CMI loss", "4 sites", "nats")),
            ("L6", "loss", ("CMI loss", "6 sites", "nats")),
            ("local_raw_pct", "local", ("Adaptive", "lift", "raw error (%)")),
            ("seed_raw_pct", "seed", ("Optimized", "S-II-P", "raw error (%)")),
        ]
    for col, key in enumerate(keys):
        left = LEFT + col * (WIDTH + GAP)
        here = {m: paths[key, m] for m in METHODS}
        page.column(left, here["local"])
        rows = [r for r in data["central" if central else "spatial"] if r["run"] == key]
        for (top, bottom), (field, scale_id, names) in zip(bounds(central), specs):
            ordinate = page.axes(left, top, bottom, scale_id, names, central)
            curves = (central_curves if central else spatial_curves)(rows, here, field)
            page.series(key, left, ordinate, curves, central)
    page.bottom(keys, paths, central)
    # A central sample must never be substituted for an earlier off-center failure.
    expected = {
        (r["run"], r["event"], r["method"] + "_raw_pct")
        for r in data["events"]
        if r["run"] in keys and r["first"] and r["op"] == "xx" and (not central or r["j"] == 4)
    }
    require(page.misses == expected, "Misplaced first nonpass")
    if all(paths[k, m]["complete"] for k in keys for m in METHODS):
        require(len(page.points) == (120 if central else 400), "Missing or extra plotted values")
    pdf.showPage()
    return len(page.points)


def check_exports(folder):
    doc = PdfReader(folder / "comparison.pdf")
    require(len(doc.pages) == 4, "Page count")
    for page, (name, keys, central) in zip(doc.pages, PAGES):
        require(not page.images, "Raster contents in PDF")
        require((float(page.mediabox.width), float(page.mediabox.height)) == (W, H), "Page size")
        text = page.extract_text()
        require(all(k in text for k in keys) and ("Five visits" in text) == central, "Page labels")
        fonts = page["/Resources"]["/Font"].values()
        require(
            all(f.get_object()["/FontDescriptor"]["/FontFile2"].get_data() for f in fonts),
            "Unembedded text",
        )
        with Image.open(folder / (name + ".png")) as img:
            require(
                img.size == (W * DPI // 72, H * DPI // 72) and abs(img.info["dpi"][0] - DPI) < 0.1,
                "PNG dimensions or resolution",
            )
            img.verify()


def export(folder, data):
    folder.mkdir(parents=True, exist_ok=True)
    for name, file in (("Book", "Vera.ttf"), ("Bold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(Path(reportlab.__file__).parent / "fonts" / file)))
    path = folder / "comparison.pdf"
    pdf = Canvas(str(path), pagesize=(W, H), invariant=1, initialFontName="Book", pageCompression=1)
    pdf.setTitle(TITLE)
    pdf.setAuthor("Canonical purification dynamics")
    for i, (name, keys, central) in enumerate(PAGES, 1):
        print(name, render(pdf, data, keys, central, i), "plotted values", flush=True)
    pdf.save()
    for i, (name, _, _) in enumerate(PAGES, 1):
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
    check_exports(folder)
    print("Verified four vector pages and four 320 dpi PNGs")
