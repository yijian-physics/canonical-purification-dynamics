"""Process-isolated, ungraded evolution on generic physical cores."""

from pathlib import Path
import os
import sys
import time
import numpy as np

from ..multilayer_scaling.worker import bonds, digest, load, record, timed
from ..multilayer_scaling.config import read, save
from ..noncommuting_drive.protocol import THREADS, hash_obj, decode
from ..noncommuting_drive import worker as original
from . import projected


def setup(y, opts):
    if opts["method"] == "siip":
        return projected.make(opts), y
    from .adaptive import make

    a = make(y, opts)
    return a, a.y.tensors


def advance(a, y, e, remaining, cut):
    if isinstance(a, original.lift.Lift):
        return a.step_map(e, cut)
    if e["op"] == "kick":
        a.rotated()
        # Physical Schmidt ceiling is never binding. Request unit-norm output
        # from the inherited paired splitter, exactly as in the local chart.
        out, info = original.paired(y, e["j"], decode(e["U"]), cut, cap=4 ** (len(y) // 2))
        return out, info, "paired"
    return original.advance(a, y, e, remaining, cut)


def run(spec):
    assert __debug__ and all(os.environ[k] == "1" for k in THREADS)
    dest = Path(spec["dest"])
    opts = spec["opts"]
    y = load(spec["input"])
    original_digest = digest(y)
    assert original_digest == spec["digest"] and hash_obj(spec["events"]) == spec["schedule_sha256"]
    started = time.time_ns()
    if opts["method"] == "lift":
        from . import adaptive  # noqa: F401
    (a, z), cost = timed(lambda: setup(y, opts))
    assert digest(y) == original_digest
    out = dict(
        opts=opts,
        input=original_digest,
        schedule_sha256=spec["schedule_sha256"],
        kick=spec["kick"],
        initial=bonds(y),
        start_ns=started,
        threads={k: os.environ[k] for k in THREADS},
        stop="interrupted",
        setup=cost,
        entered=digest(z),
        converted=bonds(z),
        calls=[],
        code=spec["code"],
    )
    y = z
    wall, cpu = cost["wall"], cost["cpu"]

    def store(i):
        if spec["snapshots"]:
            record(y, Path(spec["snapshots"]) / f"{i}.npz")
        save(dest, out)

    store(0)
    for e in spec["events"]:
        prev = digest(y)
        assert prev == (out["calls"][-1]["output"] if out["calls"] else out["entered"])
        (z, info, backend), cost = timed(
            lambda: advance(a, y, e, max(0, spec["limit"] - wall), spec["kick"])
        )
        wall += cost["wall"]
        cpu += cost["cpu"]
        assert digest(y) == prev
        row = dict(
            **{k: v for k, v in e.items() if k != "U"},
            input=prev,
            backend=backend,
            **cost,
            elapsed=wall,
            cpu_sum=cpu,
            info=info,
        )
        out["calls"].append(row)
        if z is None or wall > spec["limit"] or not all(np.all(np.isfinite(x)) for x in z):
            out["stop"] = (
                info["status"] if z is None else "budget" if wall > spec["limit"] else "nonfinite"
            )
            break
        y = z
        row.update(output=digest(y), bonds=bonds(y))
        store(e["event"])
    else:
        out["stop"] = "complete"
    out.update(elapsed=wall, cpu_sum=cpu, end_ns=time.time_ns())
    save(dest, out)
    print(dest.name, len(out["calls"]), out["stop"], round(cpu, 4), round(wall, 4), flush=True)


if __name__ == "__main__":
    run(read(Path(sys.argv[1])))
