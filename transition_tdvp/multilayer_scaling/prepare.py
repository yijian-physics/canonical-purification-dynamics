"""Prepare one immutable physical input per source outside both timed arms."""

import sys
import numpy as np
from .config import OUT, JOBS, save
from ..unified_four_regimes.physical import load_input, digest
from . import compact, extended


def observer(job):
    n, v, t = (job[k] for k in ("n", "v", "t"))
    if job["drive"]:
        from .driven import Observer
    elif n <= 13 and v:
        Observer = compact.Observer
    elif not v:
        Observer = extended.Observer
    else:
        Observer = extended.EarlyObserver
    return Observer(n, v, t)


def write_input(name, y, obs, **metadata):
    p = OUT / "inputs" / (name + ".npz")
    p.parent.mkdir(parents=True, exist_ok=True)
    err, rad = obs.score(y)
    assert err + rad + 2e-6 < 0.01
    info = dict(
        source=name,
        hash=digest(y),
        bonds=[x.shape[-1] for x in y[:-1]],
        raw=err,
        radius=rad,
        **metadata,
    )
    print(name, info["bonds"], err, rad, flush=True)
    np.savez_compressed(p, *y)
    save(p.with_suffix(".json"), info)


def prepare(names):
    for name in names:
        job = next(v for v in JOBS.values() if v["source"] == name)
        obs = observer(job)
        tol = job.get("tol", 2e-5)
        y = load_input(job["case"]) if job["n"] == 9 else obs.export(tol)
        write_input(
            name,
            y,
            obs,
            tol=tol if job["v"] and job["n"] > 9 else None,
            observer=type(obs).__module__,
            details=getattr(obs, "export_info", {}),
        )


if __name__ == "__main__":
    prepare(sys.argv[1:] or sorted(set(x["source"] for x in JOBS.values())))
