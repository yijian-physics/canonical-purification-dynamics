"""Freeze once and execute independent numerical policies."""

import datetime
import platform
import subprocess
import sys
import numpy as np
import scipy
from .design import (
    CASES,
    DATA,
    HERE,
    KICK,
    LIMIT,
    POLICIES,
    config,
    plan,
    raw,
    read,
    save,
    tag,
    parent,
)


def code(method):
    files = ["design", "launch", "worker", "projected"]
    if method == "lift":
        files.append("adaptive")
    return {k: parent.sha(HERE / (k + ".py")) for k in files}


def freeze():
    assert not (DATA / "plan.json").exists()
    save(DATA / "plan.json", plan())
    save(
        DATA / "environment.json",
        dict(
            frozen=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            sha256=parent.sha(DATA / "plan.json"),
            python=sys.version,
            platform=platform.platform(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            code=code("siip"),
        ),
    )


def launch(c, key, rep=1):
    frozen = read(DATA / "environment.json")
    assert frozen["sha256"] == parent.sha(DATA / "plan.json")
    assert parent.hash_obj(plan()) == parent.hash_obj(read(DATA / "plan.json"))
    row = config(c)
    t = tag(c, key, rep)
    path = raw(t)
    assert not path.exists() and parent.sha(parent.source(c)) == row["sha256"]
    opts = POLICIES[key]
    files = code(opts["method"])
    assert frozen["code"].items() <= files.items()
    req = parent.WORK / t / "request.json"
    save(
        req,
        dict(
            input=str(parent.source(c)),
            digest=row["digest"],
            events=row["events"],
            schedule_sha256=row["schedule_sha256"],
            opts=opts,
            kick=KICK,
            code=files,
            limit=LIMIT,
            dest=str(path),
            snapshots=str(parent.snap(t, 0).parent) if rep == 1 else None,
        ),
    )
    subprocess.run([sys.executable, "-Bu", "-m", __package__ + ".worker", str(req)], check=True)
    r = read(path)
    assert r["stop"] != "interrupted"
    if rep > 1:
        old = read(raw(tag(c, key)))

        def chain(a):
            return [a["input"], a["entered"]] + [x.get("output") for x in a["calls"]]

        assert chain(r) == chain(old) and r["stop"] == old["stop"]


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze()
    else:
        for k in sys.argv[1].split(","):
            for c in sys.argv[2:] or CASES:
                launch(c, k)
