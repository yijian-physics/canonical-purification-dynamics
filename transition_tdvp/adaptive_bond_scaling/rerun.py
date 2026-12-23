"""Replay the archived job list one process at a time into a fresh data tree."""

import csv
import subprocess
import sys

from .design import (
    DATA,
    HERE,
    WORK,
    OPTIONS,
    design,
    hash_obj,
    path,
    sha,
    save,
    read,
    log,
    name,
    grade,
)
from .run import freeze
from .score import score


def main():
    if DATA == HERE / "data":
        raise RuntimeError("Set SCALE_OUT and DRIVE_WORK to new locations.")
    if not (DATA / "system.json").exists():
        freeze()
    assert read(DATA / "plan.json") == read(HERE / "data/plan.json")
    system = read(DATA / "system.json")
    plan = read(DATA / "plan.json")
    with (HERE / "data/timing.csv").open() as f:
        rows = sorted(csv.DictReader(f), key=lambda x: int(x["start_ns"]))
    for row in rows:
        case, D, key, rep = row["case"], int(row["D"]), row["policy"], int(row["rep"])
        t = name(case, D, key, rep)
        if grade(t).exists():
            continue
        k = key.removesuffix("Scan")
        loc = WORK / "snap" / t
        events = design(case, D)[-1]
        f = path(case)
        src = system["inputs"][f.stem]
        assert sha(f) == src["sha"]
        spec = dict(
            input=str(f),
            digest=src["digest"],
            source=src["sha"],
            schedule=hash_obj(events),
            events=events,
            M=sum(e["op"] == "bath" for e in events),
            plan=system["plan"],
            kick=0.0003 if k.endswith("hi") else 0.001,
            opts=OPTIONS[k.removesuffix("hi")],
            limit=plan["limits_wall"][row["profile"]],
            rss=plan["rss_mib"],
            cap=plan["lift_stored_stop"],
            dest=str(log(t)),
            snap=str(loc),
        )
        save(loc / "spec.json", spec)
        subprocess.run(
            [sys.executable, "-Bm", __package__ + ".worker", str(loc / "spec.json")], check=True
        )
        score(t)
        assert grade(t).exists()


if __name__ == "__main__":
    main()
