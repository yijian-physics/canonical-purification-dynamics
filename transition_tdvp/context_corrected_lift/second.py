"""History-only revision. No changes to the original records or scoring code."""

import gzip, json, threading
from pathlib import Path
from unittest.mock import patch
from . import drift as d
from .feedback import Revised

CASES = (
    d.CASES
    + [(n, v, 0.21, 0.01) for n in (5, 7) for v in (0.95, 3.15)]
    + [(5, v, 0.18, 0.0025) for v in (48.0, 68.0)]
)
OUT = d.HERE / "spin2"


def jobs():
    for i, (n, *_) in enumerate(CASES):
        for arm in (["correction", "combined"] if i < 7 else d.ARMS) + ["instant"]:
            yield i, arm
            if n == 5 and arm != "instant":
                yield i, arm + "-nocut"
        if i in (0, 3, 9):
            yield i, "short"
            yield i, "nohalo"


def data(i, arm):
    return OUT / f"{i}-{arm}.json.gz"


def fresh(n, arm, make=d.fresh):
    if arm == "instant":
        ctl = Revised(n)
        ctl.memory = 0.0
        return ctl
    return make(n, arm)


def run(i, arm):
    with patch.multiple(d, CASES=CASES, Context=Revised, fresh=fresh):
        ans = d.run(i, arm)
    ans.update(launcher=d.sha(Path(__file__)), revision=d.sha(d.HERE / "revision.sha256"))
    return ans


if __name__ == "__main__":
    threading.Thread(target=d.m.watchdog, daemon=True).start()
    OUT.mkdir(exist_ok=True)
    for i, arm in jobs():
        path = data(i, arm)
        if path.exists():
            continue
        result = run(i, arm)
        s = json.dumps(result, separators=(",", ":"), default=lambda a: a.item(), allow_nan=False)
        path.write_bytes(gzip.compress(s.encode(), mtime=0))
        seq = result["sequence"]
        print(
            i,
            arm,
            len(seq),
            max(max(r["post"], r.get("continuous", 0)) for r in seq),
            seq[-1]["uncut"],
            seq[-1]["rss_error"],
            result["seconds"],
            result["rss"],
        )
