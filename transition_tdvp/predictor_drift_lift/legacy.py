"""Supplementary replay of the older, fixed-context comparator from the published mesh."""

import csv
import io
import sys
import threading
from unittest.mock import patch
from .replicate import HERE, pub, save
from ..adaptive_support_bond_lift import mesh_audit as source


def path(i, arm):
    assert arm == "current"
    return HERE / "reproduction" / f"{i}-current.json.gz"


def audit(write=False):
    with patch.object(source, "path", path):
        rows = [source.verify(i, "current") for i in range(len(pub.CASES))]
    with (pub.HERE / "mesh.csv").open() as f:
        old = [r for r in csv.DictReader(f) if r["arm"] == "current"]
    assert len(rows) == len(old) == 10
    for a, b in zip(rows, old):
        for key in ("split", "continuous", "splitting", "uncut", "rss_inc", "peak"):
            source.close(a[key], float(b[key]), 1e-5)
    buf = io.StringIO()
    tab = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    tab.writeheader()
    tab.writerows(rows)
    file = HERE / "legacy.csv"
    if write:
        file.write_text(buf.getvalue())
    else:
        assert buf.getvalue() == file.read_text()
    print(
        "Additional legacy fixed-context reproductions", len(rows), sum(r["factors"] for r in rows)
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--run"]:
        threading.Thread(target=pub.m.watchdog, daemon=True).start()
        for i in map(int, sys.argv[2:]):
            f = path(i, "current")
            if f.exists():
                continue
            rec = pub.run(i, "current")
            save(f, rec)
            print(
                i,
                rec["seconds"],
                rec["observer"],
                rec["sequence"][-1].get("continuous"),
                flush=True,
            )
    else:
        audit("--write" in sys.argv)
