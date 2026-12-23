"""Independent export checks. Requires pypdf. No solver dependencies."""

from pathlib import Path
import struct
import sys

from pypdf import PdfReader


def check(folder):
    pdf = PdfReader(folder / "four_regimes.pdf")
    assert len(pdf.pages) == 1
    page = pdf.pages[0]
    width, height = float(page.mediabox.width), float(page.mediabox.height)
    assert abs(width - 7.2 * 72) < 0.01 and abs(height - 6.34 * 72) < 0.01
    assert not page.images
    fonts = page["/Resources"]["/Font"]
    assert len(fonts) >= 2
    for key in fonts:
        font = fonts[key].get_object()
        assert font["/Subtype"] == "/Type0"
        for child in font["/DescendantFonts"]:
            sub = child.get_object()
            assert sub["/Subtype"] == "/CIDFontType2"
            assert len(sub["/FontDescriptor"]["/FontFile2"].get_data()) > 0
    data = (folder / "four_regimes.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    offset = 8
    while offset < len(data):
        size = struct.unpack(">I", data[offset : offset + 4])[0]
        if data[offset + 4 : offset + 8] == b"pHYs":
            x, y, units = struct.unpack(">IIB", data[offset + 8 : offset + 17])
            assert x == y and units == 1 and abs(x * 0.0254 - 450) < 0.1
            assert abs(w - 450 * width / 72) < 1 and abs(h - 450 * height / 72) < 1
            print(
                f"{len(fonts)} embedded TrueType fonts, no raster images in PDF, PNG {w} x {h} at 450 dpi"
            )
            return
        offset += 12 + size
    raise ValueError("no physical PNG resolution")


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
