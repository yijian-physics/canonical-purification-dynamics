"""Rebuild the Ising CP benchmarks from the Hamiltonian, one size at a time."""

import argparse
import json
import os
from pathlib import Path
from functools import partial
import platform
import subprocess
import sys

BASE = Path(__file__).resolve().parent
CODE = BASE / "solver"
CASES = ("x", "weak", "mid", "strong", "control")
SIZES = (32, 64, 128, 256)
D = {32: 16, 64: 18, 128: 22, 256: 26}


def invoke(folder, tag, script, *args, axis="Z", lowmem=False):
    env = dict(
        os.environ,
        AXIS=axis,
        ROOTS=str(folder / "roots"),
        FAST="1",
        ODD="1",
        RADIAL="0",
        LOWMEM=str(int(lowmem)),
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    cmd = [sys.executable, "-B", str(script), *map(str, args)]
    log = folder / "logs" / (tag + ".txt")
    print(f"{tag:16} {script.name} {' '.join(cmd[3:])}", flush=True)
    with log.open("w") as out:
        rc = subprocess.run(cmd, cwd=folder, env=env, stdout=out, stderr=subprocess.STDOUT)
    if rc.returncode:
        print(log.read_text()[-2400:], file=sys.stderr)
        raise SystemExit(f"Failed at {tag} (return code {rc.returncode}), see {log}")


def run_size(folder, n, cases, lowmem):
    execute = partial(invoke, lowmem=lowmem)
    execute(folder, f"input{n}", BASE / "prepare.py", "--out", ".", "--sizes", n)
    if "x" in cases and n >= 64:
        execute(folder, f"u{n}", CODE / "xb/run.py", n, D[n], 24, f"u{n}", axis="X")
        execute(
            folder,
            f"a{n}",
            CODE / "xb/refine.py",
            f"u{n}_s2",
            f"a{n}_s",
            32,
            json.dumps(dict(sweeps=2, D=D[n])),
            axis="X",
        )
        execute(
            folder,
            f"x{n}",
            CODE / "local.py",
            f"u{n}_s2",
            f"x{n}",
            32,
            json.dumps(dict(shift=0.012, relax=0.8, iters=10, sweeps=4)),
            axis="X",
        )
    for case, prefix, p in (("weak", "l", 0.10), ("mid", "k", 0.25)):
        if case not in cases or (case == "weak" and n not in (64, 128)):
            continue
        name = f"{prefix}{n}"
        execute(
            folder,
            name,
            CODE / "simulate.py",
            n,
            48,
            name,
            json.dumps(
                dict(
                    shift=0.05,
                    relax=0.85,
                    iters=10,
                    sweeps=4,
                    reflect=True,
                    forward=0.01,
                    fiters=8,
                    p=p,
                )
            ),
        )
        if case == "mid" and n >= 64:
            execute(
                folder,
                f"f{n}",
                CODE / "local.py",
                f"k{n}_1",
                f"f{n}",
                56,
                json.dumps(dict(shift=0.035, relax=0.7, iters=9, sweeps=3)),
            )
    for case, cap, label in (("strong", 48, "a"), ("control", 32, "h")):
        if case in cases:
            execute(folder, f"{case}{n}", CODE / "production.py", n, cap, label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--sizes", nargs="+", choices=SIZES, type=int, default=SIZES)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument(
        "--lowmem",
        action="store_true",
        help="regenerate blocks of right environments in all solver paths",
    )
    parser.add_argument(
        "--measure-only",
        type=Path,
        metavar="ROOTS",
        help="read final NPZs in ROOTS, regenerate clean inputs for R2 only",
    )
    args = parser.parse_args()
    folder = args.out.resolve()
    sizes = sorted(set(args.sizes))
    if not any(
        (n >= 64 and "x" in args.cases)
        or (n in (64, 128) and "weak" in args.cases)
        or ({"strong", "control", "mid"} & set(args.cases))
        for n in sizes
    ):
        parser.error("No selected size belongs to these series.")
    if folder.exists():
        parser.error("Choose a new --out directory. Existing runs are preserved.")
    if args.measure_only and not args.measure_only.is_dir():
        parser.error("--measure-only must point to a directory of solved roots")
    (folder / "logs").mkdir(parents=True)
    (folder / "roots").mkdir()
    import numpy, scipy, pandas, matplotlib

    version = dict(
        python=platform.python_version(),
        **{m.__name__: m.__version__ for m in (numpy, scipy, pandas, matplotlib)},
    )
    spec = dict(
        sizes=sizes,
        cases=args.cases,
        versions=version,
        lowmem=args.lowmem,
        measurement_only=bool(args.measure_only),
    )
    (folder / "run.json").write_text(json.dumps(spec, indent=2) + "\n")
    if args.measure_only:
        for n in sizes:
            invoke(folder, f"input{n}", BASE / "prepare.py", "--out", ".", "--sizes", n)
    else:
        for n in sizes:
            run_size(folder, n, args.cases, args.lowmem)
    roots = (args.measure_only or (folder / "roots")).resolve()
    invoke(folder, "measure", CODE / "measure_run.py", roots)
    invoke(folder, "results", BASE / "analyze.py", "--data", ".", "--out", "results", "--compare")
    print((folder / "logs/results.txt").read_text(), end="")
    print(f"Rebuilt results in {folder / 'results'}")


if __name__ == "__main__":
    main()
