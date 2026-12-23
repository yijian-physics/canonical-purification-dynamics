"""Alternating independent cold workers for shortcut-disabled prepared joins."""

import subprocess
import sys

from . import audit as a
from . import bank as b
from . import run


def folder(h):
    assert h in (7, 9)
    return a.PAIRS if h == 7 else b.HERE / "paired9"


def jobs(h):
    options = b.EXTRA["paired"]
    for repeat, order in enumerate(options["alternating"]):
        for seq, i in enumerate(order):
            arm = options["methods"][i]
            yield repeat, seq, arm, folder(h) / f"{repeat}-{seq}-{arm}.json"


def check(h):
    rows = [{} for _ in range(3)]
    cohort = b.EXTRA["paired"]
    meta = a.load(b.META / f"join{h}.json")
    assert set(folder(h).glob("*.json")) == {j[-1] for j in jobs(h)}
    for i, j, arm, p in jobs(h):
        row = a.load(p)
        a.validate(row, meta)
        assert row["arm"] == arm and row["disabled"] and "orbit" not in row["backend"]
        rows[i][arm] = row
    a0, a1 = cohort["methods"]
    if not all(r[key]["passed"] for r in rows for key in [a0, a1]):
        return dict(passed=False)
    ratios = {}
    for field in ["seconds", "cpu", "rss"]:
        ratios[field] = [r[a0][field] / r[a1][field] for r in rows]
    return dict(passed=True, ratios=ratios)


def campaign(h):
    folder(h).mkdir(exist_ok=True)
    for i, j, arm, out in jobs(h):
        if not out.exists():
            subprocess.run(
                [
                    sys.executable,
                    "-Bu",
                    "-m",
                    run.__name__,
                    "worker",
                    f"join{h}",
                    arm,
                    str(out),
                ],
                check=True,
            )
    print(h, check(h))


if __name__ == "__main__":
    for h in map(int, sys.argv[1:] or ["7", "9"]):
        campaign(h)
