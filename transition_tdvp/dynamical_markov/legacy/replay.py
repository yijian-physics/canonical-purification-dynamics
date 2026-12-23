"""Run published loss_siip cases without reading or writing archived tables."""

import argparse
import csv
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = "3381727c94cfd3f2a01093a2514509067162e342"
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("baseline", "candidate"))
    parser.add_argument("--checkout", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    if any(os.environ.get(t) != "1" for t in THREADS):
        raise RuntimeError("set numerical thread counts to one")
    root = args.checkout.resolve()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if args.role == "baseline" and (
        head != BASE or subprocess.check_output(["git", "status", "--porcelain"], cwd=root)
    ):
        raise RuntimeError("baseline must be a clean checkout of " + BASE)
    folder = args.out.resolve() / args.role
    folder.mkdir(exist_ok=True, parents=True)
    # Explicitly prevent accidental use of archived tables by imported code.
    archive = str(root / "transition_tdvp" / "loss_siip" / "results") + os.sep

    def fresh(event, info):
        if event == "open" and isinstance(info[0], str):
            if os.path.abspath(info[0]).startswith(archive):
                raise RuntimeError("archived data access in replay")

    sys.addaudithook(fresh)
    sys.path.insert(0, str(root))
    import numpy
    import scipy
    from transition_tdvp.loss_siip import extended, pump_study, study

    for mod in (extended, pump_study, study):
        assert Path(mod.__file__).resolve().parents[2] == root
    stamp = perf_counter()
    numpy.random.seed(0)
    metadata = dict(
        role=args.role,
        checkout_at_run=head,
        base=BASE,
        seed=0,
        system=platform.system(),
        machine=platform.machine(),
        python=platform.python_version(),
        numpy=numpy.__version__,
        scipy=scipy.__version__,
        threads={k: 1 for k in THREADS},
        controller=dataclasses.asdict(study.EXTENDED),
    )

    def suite(name, cases, call):
        runs, endpoints = [], []
        for case in cases:
            result, detail = call(*case)
            print(
                name,
                case,
                result.get("peak", result.get("peak_upper")),
                result["seconds"],
                flush=True,
            )
            runs.append(result)
            endpoints.extend(detail)
        write(folder / (name + ".csv"), runs)
        write(folder / (name + "_endpoints.csv"), endpoints)

    suite("short", study.cases(), lambda *case: study.measure(*case, "extended", study.EXTENDED))
    long = [("SWSSB", 16, ""), ("S120", 10, 0.0), ("S120", 10, 1.0)]
    long += [("pump", n, g) for g in (0.0, 1.0) for n in (64, 256)]
    suite("long", long, lambda *case: extended.long_case(*case, study.EXTENDED, "extended"))
    suite(
        "historical",
        [(long[0], 8.0), (long[2], 0.125)],
        lambda case, end: extended.long_case(*case, study.SHARED, "controlled", end),
    )
    suite("spatial", pump_study.CASES, pump_study.run)
    metadata.update(
        elapsed=perf_counter() - stamp, maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    )
    files = [
        Path(obj.__file__).resolve()
        for obj in tuple(sys.modules.values())
        if getattr(obj, "__file__", None) and str(obj.__file__).endswith(".py")
    ]
    metadata["sources"] = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if root in p.parents and p != Path(__file__).resolve()
    }
    metadata["tables"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.csv")
    }
    (folder / "run.json").write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
