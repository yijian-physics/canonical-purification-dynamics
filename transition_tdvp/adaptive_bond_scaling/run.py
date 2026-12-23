"""Prepare physical inputs, freeze rules, dispatch without feedback."""

import datetime, platform, sys, subprocess
import numpy as np
import scipy
from .design import (
    OPTIONS,
    SIZES,
    WORK,
    T,
    DATA,
    plan,
    sha,
    hash_obj,
    design,
    name,
    log,
    path,
    read,
    save,
    LIMITS,
)
from ..dynamical_markov.spatial_reference import prefix_root
from ..multilayer_scaling.worker import load, record, digest


def freeze():
    assert not (DATA / "plan.json").exists()
    for n in SIZES:
        f = path(f"{n}bweak")
        if not f.exists():
            record(prefix_root(n, T), f)
    save(DATA / "plan.json", plan())
    save(
        DATA / "system.json",
        dict(
            plan=sha(DATA / "plan.json"),
            time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            python=sys.version,
            numpy=np.__version__,
            scipy=scipy.__version__,
            platform=platform.platform(),
            inputs={
                f.stem: dict(sha=sha(f), digest=digest(load(f)))
                for n in SIZES
                for c in "bd"
                for f in [path(f"{n}{c}weak")]
                if f.exists()
            },
        ),
    )


def launch(case, D, key, profile="normal", r=1):
    n, v, p, events = design(case, D)
    t = name(case, D, key, r)
    if log(t).exists():
        return
    frozen = read(DATA / "system.json")
    assert frozen["plan"] == sha(DATA / "plan.json") and read(DATA / "plan.json") == plan()
    f = path(case)
    src = frozen["inputs"][f.stem]
    assert src["sha"] == sha(f)
    loc = WORK / "snap" / t
    req = loc / "spec.json"
    opts = OPTIONS[key.removesuffix("hi")]
    save(
        req,
        dict(
            input=str(f),
            digest=src["digest"],
            source=src["sha"],
            schedule=hash_obj(events),
            events=events,
            M=sum(e["op"] == "bath" for e in events),
            plan=frozen["plan"],
            kick=0.0003 if key.endswith("hi") else 0.001,
            opts=opts,
            limit=LIMITS[profile],
            rss=plan()["rss_mib"],
            cap=plan()["lift_stored_stop"],
            dest=str(log(t)),
            snap=str(loc) if r == 1 else None,
        ),
    )
    subprocess.run([sys.executable, "-Bm", __package__ + ".worker", str(req)], check=True)


def batch(arg):
    if arg == "freeze":
        return freeze()
    cases, D, keys, profile, *rep = arg.split(":")
    for r in map(int, rep[0].split(",")) if rep else [1]:
        for case in cases.split(","):
            ks = keys.split(",")
            for k in ks if r % 2 else reversed(ks):
                launch(case, int(D), k, profile, r)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        batch(arg)
