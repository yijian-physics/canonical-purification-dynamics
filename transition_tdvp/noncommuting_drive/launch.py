"""Lock settings, then run physical jobs in independent processes."""

import datetime
import os
import platform
import subprocess
import sys

import numpy as np
import scipy

from ..multilayer_scaling.config import read, save
from .protocol import (
    BASE,
    CUT,
    DATA,
    LIMIT,
    M,
    METHODS,
    OPTIONS,
    ORDER,
    ROOT,
    THREADS,
    WORK,
    hash_obj,
    log,
    plan,
    sha,
    snap,
    source,
)


def freeze():
    assert __debug__ and all(os.environ[k] == "1" for k in THREADS)
    f = DATA / "plan.json"
    assert not f.exists() and not (DATA / "runs").exists()
    parent = subprocess.check_output(
        ["git", "rev-parse", BASE + "^{tree}"], cwd=ROOT, text=True
    ).strip()
    save(f, plan())
    save(
        DATA / "environment.json",
        dict(
            plan_sha256=sha(f),
            base_tree=parent,
            frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            python=sys.version,
            platform=platform.platform(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            cpu_count=os.cpu_count(),
            threads={k: os.environ[k] for k in THREADS},
        ),
    )


def check():
    assert sha(DATA / "plan.json") == read(DATA / "environment.json")["plan_sha256"]
    assert hash_obj(plan()) == hash_obj(read(DATA / "plan.json"))


def launch(tag, method, src, digest, events):
    path = log(tag)
    assert not path.exists()
    request = WORK / tag / "request.json"
    save(
        request,
        dict(
            input=str(src),
            digest=digest,
            events=events,
            schedule_sha256=hash_obj(events),
            method=method,
            opts=OPTIONS[method],
            M=M,
            cut=CUT,
            limit=LIMIT,
            dest=str(path),
            snapshots=str(snap(tag, 0).parent),
        ),
    )
    subprocess.run([sys.executable, "-Bu", "-m", __package__ + ".worker", str(request)], check=True)
    assert read(path)["stop"] != "interrupted"


def trajectory(c, m):
    check()
    row = read(DATA / "plan.json")["configs"][c]
    assert sha(source(c)) == row["sha256"]
    print(c, flush=True)
    launch(c + "-" + m, m, source(c), row["digest"], row["events"])


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        for c in sys.argv[2:] or ORDER:
            for m in METHODS if sys.argv[1] == "both" else [sys.argv[1]]:
                trajectory(c, m)
