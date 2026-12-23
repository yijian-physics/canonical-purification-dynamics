"""Add live vector text and page furniture with ReportLab. Never rasterize the plots."""

import io
import sys
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

PAGES = [
    (
        "SPATIAL SUPPORT",
        "A ten-site plateau shifts under driving",
        "Minimum contiguous support for one exact-input bath update, maximized over positions and bath maps.",
        "After five edge-driven sweeps at V = 0, the worst width is 11 for odd N from 11 through 63. At 99 sites the first sweep alone",
        "needs 21 sites if the 1% budget is shared among all five sweeps. The local optimum does not bound the fitting or storage cost.",
    ),
    (
        "COMPUTATIONAL COST",
        "Which runs achieved 1% accuracy?",
        "Five sweeps with matched 0.001 kick tolerance. Compare full costs only between filled circles at the same N.",
        "Symbols show measured cost through the last attempt, including work after a miss. Vertical ranges span passing repetitions.",
        "Each column uses its own size labels. Peak resident memory includes the interpreter. The solver clock excludes grading and preparation.",
    ),
    (
        "TRAJECTORIES",
        "Strong baths expose the six-site support limit",
        "Nine spins, five sweeps, four bath maps per sweep. The transfer policies use adaptive lift ranks and published S-II-P corrections.",
        "The horizontal line marks 1% guarded error. Pale lines mark kicks. Error curves continue after the first miss for diagnosis.",
        "The loss display floors values at 1e-9 nats. Bonds at event zero include conversion. Loss is measured before minus after each bath.",
    ),
    (
        "CUMULATIVE BATH EFFECT",
        "Small losses can accumulate past 1%",
        "Nine spins, 75 sweeps and 300 bath maps at p = 0.0000075. The omitted-bath root includes every kick.",
        "Every four- and six-site loss is below 0.0001 nats. The reference with baths omitted finishes above 1% for both couplings.",
        "Vertical end marks denote incomplete runs. The lift uses 0.0015 bath tolerance. Exact reference data continue beyond solver stops.",
    ),
    (
        "FIXED ENDPOINT",
        "Subdividing a bath changes its per-step loss",
        "Nine spins, five sweeps. One update at P = 0.000125 and sixteen smaller updates give the same density after every group.",
        "Step loss is the peak over common widths and substeps, floored at 1e-9 nats. Errors are sampled after each completed group.",
        "Solid curves are merged, dashed curves are split. Vertical separators mark kicks. A short curve ends at the last measured group.",
    ),
]


def build(body, target):
    pdf = PdfReader(body)
    out = PdfWriter()
    assert len(pdf.pages) == len(PAGES)
    for i, (page, text) in enumerate(zip(pdf.pages, PAGES), 1):
        w, h = map(float, (page.mediabox.width, page.mediabox.height))
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=(w, h), invariant=1)
        navy = "#163249"
        teal = "#007870"
        slate = "#455c70"

        def label(x, y, t, size, color=navy, bold=False, c=c, w=w):
            c.setFillColor(HexColor(color))
            font = "Helvetica-Bold" if bold else "Helvetica"
            c.setFont(font, size)
            assert x + c.stringWidth(t, font, size) < w - 20, t
            c.drawString(x, y, t)

        label(52, h - 32, f"{i:02d}   /   {text[0]}", 10, teal, True)
        label(w - 242, h - 32, "CANONICAL PURIFICATION DYNAMICS", 9, slate, True)
        label(52, h - 65, text[1], 24, navy, True)
        label(52, h - 86, text[2], 11.5, slate)
        c.setStrokeColor(HexColor("#b9cfd2"))
        c.line(52, 64, w - 35, 64)
        label(52, 44, text[3], 11, navy)
        label(52, 27, text[4], 11, slate)
        c.save()
        page.merge_page(PdfReader(io.BytesIO(buf.getvalue())).pages[0])
        out.add_page(page)
    out.add_metadata(
        {
            "/Title": "Spatial support and the cost of 1% purification accuracy",
            "/Author": "Canonical purification dynamics",
        }
    )
    with Path(target).open("wb") as f:
        out.write(f)


def check(target):
    from PIL import Image

    p = Path(target)
    pdf = PdfReader(p)
    assert len(pdf.pages) == 5
    for i, (pg, labels) in enumerate(zip(pdf.pages, PAGES), 1):
        assert not pg.images and labels[1] in pg.extract_text()
        with Image.open(p.with_name(f"page-{i}.png")) as im:
            assert im.width >= 4000 and im.height >= 2600
            im.verify()
    print("Verified five vector pages and high-resolution PNGs")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        build(*sys.argv[1:])
