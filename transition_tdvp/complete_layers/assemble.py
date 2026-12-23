"""Overlay running titles and captions while keeping all chart paths vector."""

import json, io, sys, os, subprocess
from pathlib import Path
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

out = Path(os.environ.get("PLOT_OUT", Path(__file__).parent / "figures"))
file = out / "comparison.pdf"


def assemble():
    pages = json.loads((out / "headers.json").read_text())
    panels = PdfReader(out / "panels.pdf")
    assert len(panels.pages) == len(pages)
    doc = PdfWriter()
    doc.add_metadata(
        {
            "/Title": "Complete dissipative layers on periodic rings",
            "/Author": "Canonical purification dynamics",
        }
    )
    for i, (page, (key, title, sub, note)) in enumerate(zip(panels.pages, pages), 1):
        w, h = float(page.mediabox.width), float(page.mediabox.height)
        b = io.BytesIO()
        c = Canvas(b, pagesize=(w, h), invariant=1)

        def label(x, y, text, pt, bold=False, col="#132F43"):
            font = "Helvetica-Bold" if bold else "Helvetica"
            assert x + c.stringWidth(text, font, pt) < w - 12, (key, text)
            c.setFont(font, pt)
            c.setFillColor(HexColor(col))
            c.drawString(x, y, text)

        c.setFillColor(HexColor("#007968"))
        c.rect(0, h - 5, w, 5, stroke=0, fill=1)
        label(37, h - 32, title, 19, True)
        label(37, h - 53, sub, 10.3)
        label(w - 128, h - 28, f"DYNAMICS    {i:02d} / {len(pages):02d}", 9, True, "#007968")
        c.setStrokeColor(HexColor("#CDDCE3"))
        c.line(37, 40, w - 30, 40)
        label(37, 20, note, 9.7, False, "#405866")
        c.save()
        b.seek(0)
        page.merge_page(PdfReader(b).pages[0])
        doc.add_page(page)
    doc.write(file)
    for i, (key, *_) in enumerate(pages, 1):
        subprocess.run(
            [
                "pdftoppm",
                "-png",
                "-singlefile",
                "-f",
                str(i),
                "-l",
                str(i),
                "-r",
                "155",
                str(file),
                str(out / key),
            ],
            check=True,
        )
    (out / "headers.json").unlink()
    (out / "panels.pdf").unlink()


def check():
    doc = PdfReader(file)
    assert len(doc.pages) == (9 if "preview" in sys.argv else 17) and len(
        list(out.glob("*.png"))
    ) == (9 if "preview" in sys.argv else 17)
    for p in doc.pages:
        text = p.extract_text()
        assert "DYNAMICS" in text and "N" in text and "D" in text
        assert len(p.get_contents().get_data()) > 5000
    for png in out.glob("*.png"):
        with png.open("rb") as f:
            header = f.read(24)
            assert header.startswith(b"\x89PNG") and int.from_bytes(header[16:20], "big") > 1800
    print("Checked all vector pages and PNG exports.")


if __name__ == "__main__":
    if "check" not in sys.argv:
        assemble()
    check()
