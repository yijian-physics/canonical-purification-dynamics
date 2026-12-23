"""Fresh 75-sweep strong companion baselines. The reviewed runs stop at 20 sweeps."""

import sys

from ..adaptive_bond_scaling.design import design, hash_obj, read, save, sha
from .old_run import ARCHIVE, DATA, LIMIT, run

FOLDER = DATA.parent / "strongold"
JOBS = tuple("9" + c + "half-" + k for c in "bd" for k in ("tail1500", "published"))
PLAN = FOLDER / "plan.json"


def freeze():
    assert not PLAN.exists()
    save(
        PLAN,
        dict(
            D=75,
            limit=LIMIT,
            rss=2050,
            cap=256,
            kick=0.001,
            baseline=sha(ARCHIVE / "plan.json"),
            schedules={k: hash_obj(design(k.split("-")[0], 75)[-1]) for k in JOBS},
            criterion="One unchanged attempt. Grade all accepted events, input and conversion with the inherited 1% guarded criterion.",
        ),
    )


def launch(key):
    t = read(PLAN)
    assert t["limit"] == LIMIT and t["baseline"] == sha(ARCHIVE / "plan.json")
    assert t["schedules"][key] == hash_obj(design(key.split("-")[0], 75)[-1])
    if not (FOLDER / (key + ".json.gz")).exists():
        run(key, depth=75, folder=FOLDER)
    from .old_score import score

    if not (FOLDER / (key + ".scores.json.gz")).exists():
        score(key, strong=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        freeze()
    elif sys.argv[1:] in (["check"], ["tables"]):
        from .old_score import report

        report(sys.argv[1] == "check", JOBS)
    else:
        for key in sys.argv[1:] or JOBS:
            launch(key)
