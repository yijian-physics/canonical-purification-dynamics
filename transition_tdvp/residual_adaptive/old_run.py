"""Run fresh baseline trajectories in isolated processes with the archived worker."""

import os
import subprocess
import sys
from pathlib import Path

from ..adaptive_bond_scaling.design import (
    OPTIONS,
    WORK,
    design,
    hash_obj,
    path,
    read,
    save,
    sha,
)

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "adaptive_bond_scaling/data"
DATA = Path(os.environ.get("SCALE_OUT", HERE / "data")) / "old"
TEMP = WORK.parent / "old"
JOBS = {
    "9duniform-published": 75,
    "9buniform-tail1500": 75,
    "9duniform-tail1500": 75,
    "9buniform-published": 75,
    "11dweak-short": 5,
}
LIMIT = 1200


def run(key, *, depth=None, folder=DATA):
    case, k = key.split("-")
    _, _, _, e = design(case, depth or JOBS[key])
    f = path(case)
    s = read(ARCHIVE / "system.json")
    i = s["inputs"][f.stem]
    assert sha(f) == i["sha"] and s["plan"] == sha(ARCHIVE / "plan.json")
    loc = TEMP / key
    req = loc / "spec.json"
    dest = folder / (key + ".json.gz")
    save(
        req,
        dict(
            input=str(f),
            digest=i["digest"],
            source=i["sha"],
            events=e,
            M=sum(x["op"] == "bath" for x in e),
            schedule=hash_obj(e),
            plan=s["plan"],
            kick=0.001,
            opts=OPTIONS[k],
            limit=LIMIT,
            rss=2050,
            cap=256,
            dest=str(dest),
            snap=str(loc),
        ),
    )
    subprocess.run(
        [sys.executable, "-Bm", "transition_tdvp.adaptive_bond_scaling.worker", str(req)],
        check=True,
    )


if __name__ == "__main__":
    for key in sys.argv[1:] or JOBS:
        run(key)
