"""Propagate only the physical density. Save even-sector roots in scratch for offline scoring."""

import sys

import numpy as np

from ..multilayer_scaling.config import read, save
from .launch import check
from .observer import Observer, validate
from .protocol import DATA, WORK, N, T, ORDER, decode, sha, HERE


def rootfile(c, i):
    return WORK / "roots" / c / f"{i}.npy"


def path(c):
    return DATA / "reference" / (c + ".json.gz")


def compute(c):
    check()
    cfg = read(DATA / "plan.json")["configs"][c]
    r = Observer(N, cfg["v"], T)
    rootfile(c, 0).parent.mkdir(parents=True, exist_ok=True)

    def store(i):
        f = rootfile(c, i)
        np.save(f, r.root)
        return sha(f)

    out = dict(
        case=c,
        initial=dict(**r.checks, entropy=r.h, root_sha256=store(0)),
        rows=[],
        implementation=sha(HERE / "observer.py"),
        schedule=cfg["schedule_sha256"],
    )
    for e in cfg["events"]:
        result = r.bath(e["j"], e["q"]) if e["op"] == "bath" else r.kick(e["j"], decode(e["U"]))
        out["rows"].append(
            dict(
                **{k: v for k, v in e.items() if k != "U"}, **result, root_sha256=store(e["event"])
            )
        )
    save(path(c), out)
    print(
        c,
        [
            round(max(x["L4"] for x in out["rows"] if x["layer"] == layer and x["op"] == "bath"), 6)
            for layer in range(1, 6)
        ],
        flush=True,
    )


if __name__ == "__main__":
    if "validate" in sys.argv:
        save(DATA / "validation.json", validate())
    else:
        for c in sys.argv[1:] or ORDER:
            compute(c)
