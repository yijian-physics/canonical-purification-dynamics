"""Alternate fresh single-process runs of one case from each legacy backend."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import median

if __package__:
    from .replay import BASE, HERE, ROOT, THREADS, write
else:
    from replay import BASE, HERE, ROOT, THREADS, write


def run_one(root):
    sys.path.insert(0, str(root))
    import numpy
    from transition_tdvp.loss_siip import study, pump_study

    assert Path(study.__file__).resolve().parents[2] == root
    numpy.random.seed(0)
    for case in [
        ("SWSSB", 16, "seeded", 0.0, 1.0),
        ("S120", 8, "biased", 0.0, 1.0),
        ("pump", 64, "pair", 0.0, 0.5),
    ]:
        result, _ = study.measure(*case, "extended", study.EXTENDED)
        yield result["model"], result["peak"], result["seconds"]
    result, _ = pump_study.run(*pump_study.CASES[0])
    yield "spatial", result["peak_upper"], result["seconds"]


def run(baseline, out):
    git = lambda *a: subprocess.check_output(["git", *a], cwd=baseline, text=True).strip()
    assert git("rev-parse", "HEAD") == BASE and not git("status", "--porcelain")
    assert all(os.environ.get(k) == "1" for k in THREADS)
    paired = [("baseline", baseline), ("candidate", ROOT)]
    rows = []
    for i in range(3):
        for role, root in paired if i % 2 == 0 else paired[::-1]:
            data = subprocess.check_output(
                [sys.executable, str(Path(__file__).resolve()), str(root), "--worker"], text=True
            )
            for name, peak, seconds in json.loads(data):
                assert peak < 0.01
                rows.append(dict(repeat=i + 1, role=role, case=name, peak=peak, seconds=seconds))
    out.mkdir(exist_ok=True, parents=True)
    write(out / "timing.csv", rows)
    for name in ("SWSSB", "S120", "pump", "spatial"):
        assert len({x["peak"] for x in rows if x["case"] == name}) == 1
        for role, _ in paired:
            t = [x["seconds"] for x in rows if x["case"] == name and x["role"] == role]
            print(name, role, "median", median(t), "range", min(t), max(t))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(list(run_one(args.checkout.resolve()))))
    else:
        run(args.checkout.resolve(), args.out)
