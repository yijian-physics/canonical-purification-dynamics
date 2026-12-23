"""Fresh process. No access to CMI, grades or reference states."""

import os, sys, time
from pathlib import Path
import numpy as np
from ..multilayer_scaling.config import read, save
from ..multilayer_scaling.worker import load, bonds, timed, digest, record
from ..noncommuting_drive.protocol import THREADS, hash_obj
from ..adaptive_drive.worker import advance, original
from ..adaptive_drive import adaptive, projected


def setup(y, M, o):
    if o.get("cap"):
        return original.setup(y, "lift", M, {})
    if o["method"] == "lift":
        a = adaptive.make(y, o, M)
        return a, a.y.tensors
    cls = (
        projected.siip.Controller if (o["scale"], o["iterations"]) == (1.0, 17) else projected.Grid
    )
    a = cls(M, stopping="legacy", budget="legacy")
    a.settings = o
    return a, y


def run(s):
    assert __debug__ and all(os.environ.get(k) == "1" for k in THREADS)
    dest = Path(s["dest"])
    y = load(s["input"])
    h = digest(y)
    assert h == s["digest"] and hash_obj(s["events"]) == s["schedule"]
    o = s["opts"]
    fn = original.advance if "cap" in o else advance
    r = dict(
        start_ns=time.time_ns(),
        initial=bonds(y),
        input=h,
        calls=[],
        **{k: s[k] for k in ["M", "kick", "opts", "schedule", "plan", "limit", "source"]},
    )
    (a, z), cost = timed(lambda: setup(y, s["M"], o))
    r.update(setup=cost, entered=digest(z), converted=bonds(z))
    assert digest(y) == h
    y = z

    def store(i):
        if s["snap"]:
            record(y, Path(s["snap"]) / f"{i}.npz")

    store(0)
    wall, cpu = cost["wall"], cost["cpu"]
    stop = "complete"
    prev = r["entered"]
    for e in s["events"]:
        if cost["rss"] > s["rss"] or wall >= s["limit"]:
            stop = "rss" if cost["rss"] > s["rss"] else "time"
            break
        if o["method"] == "lift" and max(bonds(y)) > s["cap"]:
            stop = "storage"
            break
        (z, info, backend), cost = timed(lambda: fn(a, y, e, s["limit"] - wall, s["kick"]))
        assert digest(y) == prev
        wall += cost["wall"]
        cpu += cost["cpu"]
        row = dict(
            **{k: v for k, v in e.items() if k != "U"},
            input=prev,
            info=info,
            backend=backend,
            **cost,
        )
        r["calls"].append(row)
        if z is None or not all(np.isfinite(x).all() for x in z):
            stop = info["status"] if z is None else "nonfinite"
            break
        y = z
        prev = digest(y)
        row.update(output=prev, bonds=bonds(y))
        store(e["event"])
        if wall > s["limit"] or cost["rss"] > s["rss"]:
            stop = "time" if wall > s["limit"] else "rss"
            break
    r.update(cpu=cpu, wall=wall, stop=stop, end_ns=time.time_ns())
    save(dest, r)
    print(
        dest.name,
        len(r["calls"]),
        stop,
        round(cpu, 3),
        round(wall, 3),
        round(max([r["setup"]["rss"]] + [x["rss"] for x in r["calls"]])),
        flush=True,
    )


if __name__ == "__main__":
    run(read(Path(sys.argv[1])))
