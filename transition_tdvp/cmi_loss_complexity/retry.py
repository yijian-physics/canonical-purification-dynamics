"""Regrade the full set of original N=9 time stops at a doubled allowance."""

import sys
from .interior import threading, watchdog, HERE, OUT, label, trial, verify, write, read


def selected():
    for f in sorted(OUT.glob("main_9_*.json.gz")):
        obj = read(f)
        if obj["ranked"]["status"] == "budget":
            yield obj["v"], obj["t"], obj["p"]


if __name__ == "__main__":
    part = sys.argv[1]
    identity = verify()
    if part == "select":
        (HERE / "stops.txt").write_text("".join(f"{v} {t} {p}\n" for v, t, p in selected()))
    else:
        threading.Thread(target=watchdog, daemon=True).start()
        for k, line in enumerate((HERE / "stops.txt").read_text().splitlines()):
            row = (9, *map(float, line.split()), "retry")
            path = OUT / (label(*row) + ".json.gz")
            if k % 3 != int(part) or path.exists():
                continue
            x = trial(*row, identity, k % 2)
            write(path, x)
            print(k, row, x["ranked"]["status"], x["ranked"]["peak"], x["rss"], flush=True)
