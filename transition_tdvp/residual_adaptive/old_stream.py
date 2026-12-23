"""Predeclare and run unmodified spatial algorithms past the dense workspace threshold."""

import datetime
import os
import platform
import subprocess
import sys

import numpy as np
import scipy

from ..adaptive_bond_scaling.design import (
    OPTIONS,
    design,
    hash_obj,
    path,
    plan,
    read,
    save,
    sha,
)
from ..multilayer_scaling.worker import digest, load
from ..noncommuting_drive.protocol import THREADS
from .old_run import ARCHIVE, DATA, TEMP

FOLDER = DATA.parent / "stream"
PLAN = DATA.parent / "streaming_plan.json"
CASES = [
    str(n) + c + s
    for n in (11, 13, 19, 31, 47, 63)
    for c in ("bd" if n <= 13 else "b")
    for s in ("weak", "half")
]
REPEAT = {"11bweak", "11dhalf", "47bhalf", "13dweak", "63bweak"}


def prepared(case):
    f = path(case)
    return f if f.exists() else ARCHIVE / "inputs" / f.name


def choose(events, method):
    if method == "lift":
        return "tail1500"
    return (
        "short"
        if max((e["q"] for e in events if e["op"] == "bath"), default=0.0) < 0.04
        else "published"
    )


def freeze():
    assert not PLAN.exists()
    assert all(os.environ.get(k) == "1" for k in THREADS)
    prev = read(ARCHIVE / "system.json")
    assert sha(ARCHIVE / "plan.json") == prev["plan"] and plan() == read(ARCHIVE / "plan.json")
    tasks = {}
    for case in CASES:
        n, v, p, events = design(case, 5)
        f = prepared(case)
        src = prev["inputs"][f.stem]
        assert sha(f) == src["sha"] and digest(load(f)) == src["digest"]
        assert 16 * 4**n > 8 * 2**20
        for method in ("lift", "siip"):
            k = choose(events, method)
            tasks[case + "-" + k] = dict(
                case=case,
                key=k,
                source=src["sha"],
                digest=src["digest"],
                opts=OPTIONS[k],
                limit=480 if n == 11 else 200,
                schedule=hash_obj(events),
                M=sum(e["op"] == "bath" for e in events),
            )
    save(
        PLAN,
        dict(
            frozen=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            baseline=prev["plan"],
            worker=sha(ARCHIVE.parent / "worker.py"),
            python=sys.version,
            numpy=np.__version__,
            scipy=scipy.__version__,
            platform=platform.platform(),
            threads={k: os.environ[k] for k in THREADS},
            D=5,
            cap=256,
            rss=2050,
            kick=0.001,
            tasks=tasks,
            selection="For complex128 matrix storage above 8 MiB, use inherited spatial algorithms unchanged. Lift uses tail1500. S-II-P uses short for max bath probability < 0.04 and published otherwise.",
            criterion="Input, conversion and every event must have guarded upper error strictly below 0.01, with all outputs delivered and no resource or numerical stop.",
            repetition="One primary independent worker per task. Additional alternating process repetitions where resources permit, with priorities listed. No retries substitute for a stopped trajectory.",
            priority=sorted(REPEAT),
            randomness="deterministic",
        ),
    )


def label(key, rep):
    return key if rep == 1 else f"{key}-{rep}"


def launch(key, rep=1):
    frozen = read(PLAN)
    task = frozen["tasks"][key]
    case = task["case"]
    f = prepared(case)
    events = design(case, 5)[-1]
    assert sha(f) == task["source"] and hash_obj(events) == task["schedule"]
    assert frozen["baseline"] == sha(ARCHIVE / "plan.json") and frozen["worker"] == sha(
        ARCHIVE.parent / "worker.py"
    )
    assert choose(events, task["opts"]["method"]) == task["key"]
    tag = label(key, rep)
    dest = FOLDER / (tag + ".json.gz")
    loc = TEMP / "stream" / tag
    if not dest.exists():
        req = loc / "spec.json"
        save(
            req,
            dict(
                input=str(f),
                events=events,
                plan=sha(PLAN),
                dest=str(dest),
                snap=str(loc),
                **{k: frozen[k] for k in ("rss", "cap", "kick")},
                **{k: v for k, v in task.items() if k not in ("case", "key")},
            ),
        )
        subprocess.run(
            [sys.executable, "-Bm", "transition_tdvp.adaptive_bond_scaling.worker", str(req)],
            check=True,
        )


def order(args):
    tasks = read(PLAN)["tasks"]
    for selector in args or ["*"]:
        sel, _, r = selector.partition(":")
        rep = int(r or 1)
        if sel == "*":
            keys = list(tasks)
        elif sel in tasks:
            keys = [sel]
        else:
            keys = [k for k, s in tasks.items() if s["case"] == sel]
            if not keys:
                raise ValueError(sel)
        for key in keys[:: 1 if rep % 2 else -1]:
            yield key, rep


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        freeze()
    else:
        for item in order(sys.argv[1:]):
            launch(*item)
