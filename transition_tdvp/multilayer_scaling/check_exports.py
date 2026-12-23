"""Inspect vector embedding and matching physical raster sizes without matplotlib."""

import json, struct, sys
from pathlib import Path
from pypdf import PdfReader


def check(folder):
    pages = json.loads((folder / "checks.json").read_text())["pages"]
    pdf = PdfReader(folder / "comparison.pdf")
    assert len(pdf.pages) == len(pages) == 13
    for page, (name, count) in zip(pdf.pages, pages.items()):
        assert count > 0 and not page.images
        fonts = page["/Resources"]["/Font"]
        assert len(fonts) >= 2
        for key in fonts:
            font = fonts[key].get_object()
            assert font["/Subtype"] == "/Type0"
            for child in font["/DescendantFonts"]:
                sub = child.get_object()
                assert (
                    sub["/Subtype"] == "/CIDFontType2"
                    and sub["/FontDescriptor"]["/FontFile2"].get_data()
                )
        data = (folder / (name + ".png")).read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        w, h = struct.unpack(">II", data[16:24])
        assert abs(w - 320 * float(page.mediabox.width) / 72) < 1.1
        assert abs(h - 320 * float(page.mediabox.height) / 72) < 1.1
        off = data.index(b"pHYs") + 4
        x, y, units = struct.unpack(">IIB", data[off : off + 9])
        assert x == y and units == 1 and abs(x * 0.0254 - 320) < 0.1
    print("Verified 13 vector pages, embedded TrueType, no raster images, matching 320 dpi PNGs")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
