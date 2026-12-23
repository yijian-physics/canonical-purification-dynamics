"""Common schedules and search grid, indexed only by numerical policy."""

import os
from pathlib import Path

from ..noncommuting_drive import protocol as parent
from ..multilayer_scaling.config import read, save

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("AD_OUT", HERE / "data")).resolve()
BASE = "b94ba1e3cd0db2ee7fab7600dba27ba12b0210a3"
CASES = parent.ORDER[:4]
KICK = 0.001
LIMIT = 1200
POLICIES = {
    "published": dict(method="siip", scale=1.0, iterations=17),
    "short": dict(method="siip", scale=1.0, iterations=2),
    "economy": dict(method="siip", scale=1.6, iterations=3),
    "lean": dict(method="siip", scale=2.5, iterations=1),
    **{
        f"tail{k}": dict(method="lift", bath=k * 1e-6)
        for k in [30, 500, 1500, 3000, 5000, 8000, 12000]
    },
}


def plan():
    doc = read(parent.DATA / "plan.json")
    assert (
        parent.sha(parent.DATA / "plan.json")
        == read(parent.DATA / "environment.json")["plan_sha256"]
    )
    return dict(
        base=BASE,
        source_plan=parent.sha(parent.DATA / "plan.json"),
        cases={
            c: {k: r[k] for k in ("source", "sha256", "digest", "schedule_sha256", "p", "v")}
            for c in CASES
            for r in [doc["configs"][c]]
        },
        policies=POLICIES,
        kick=KICK,
        limit=LIMIT,
        goal=0.01,
        rank="minimum satisfying local squared tail budget; no imposed cap",
        metric="Minimum full-run CPU among guarded passes, with wall, RSS and rank reported. Repeat finalists.",
        controller="Published lift and overlap-predictor midpoint. Compare projected iteration limits and uniform numerical scales. No oracle or trajectory restarts.",
    )


def raw(tag):
    return DATA / "runs" / (tag + ".json.gz")


def graded(tag):
    return DATA / "scores" / (tag + ".json.gz")


def config(c):
    return read(parent.DATA / "plan.json")["configs"][c]


def tag(c, key, rep=1):
    return f"{c}-{key}-{rep}"
