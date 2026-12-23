"""Separate follow-up connected probes chosen from a physical scan."""

from pathlib import Path
from unittest.mock import patch
import argparse
import json
import subprocess
import sys
from . import campaign as sim

CASES = [
    (5, 64.0, 0.2, [0.0, 0.5], [0.05, 0.01, 0.0025, 0.001]),
    (7, 1.4, 0.85, [0.0], [0.05, 0.025]),
]
FOLDER = sim.ROOT / "corners"


def manifest(i, m):
    n, v, t, p, meshes = CASES[i]
    return dict(
        n=n,
        v=v,
        t=t,
        baths=p,
        ceiling=meshes[m - 1] if m else None,
        driver=sim.sha(Path(__file__).read_bytes()),
        plan=sim.sha((sim.ROOT / "CORNERS.md").read_bytes()),
    )


def jobs():
    for i, (_, _, _, _, meshes) in enumerate(CASES):
        for m in range(len(meshes) + 1):
            yield i, m, "lift" if m else "ranked"


def run(args):
    i, m = args.case, args.mesh
    details = manifest(i, m)
    n, v, t, p, meshes = CASES[i]
    arm = "lift" if m else "ranked"
    out = args.out / str(m)
    task = argparse.Namespace(
        cache=args.cache / str(m), case=i, arm=arm, method=args.method, out=out
    )
    grid = sim.lift.grid
    # Only the physical scheduling functions are replaced. No solver settings change.
    with (
        patch.multiple(
            sim, CASES=[r[:2] for r in CASES], clocks=lambda V: [t], baths=lambda T, V: p
        ),
        patch.object(sim.lift, "grid", lambda times, dt: grid(times, details["ceiling"] or dt)),
    ):
        sim.job(task)
    (out / f"{i}-{arm}" / f"{args.method}_adapter.json").write_text(
        json.dumps(details, indent=2) + "\n"
    )


def audit(folder=FOLDER):
    from .corners_audit import score

    return score(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--case", type=int)
    parser.add_argument("--mesh", type=int)
    parser.add_argument("--method", choices=["prep", *sim.ARMS])
    args = parser.parse_args()
    if args.method:
        run(args)
    else:
        if args.cache:
            for i, m, arm in jobs():
                for method in ("prep", arm):
                    if not (args.out / str(m) / f"{i}-{arm}" / f"{method}_adapter.json").exists():
                        subprocess.run(
                            [
                                sys.executable,
                                "-Bu",
                                "-m",
                                __package__ + ".corners",
                                str(args.cache),
                                "--out",
                                str(args.out),
                                "--case",
                                str(i),
                                "--mesh",
                                str(m),
                                "--method",
                                method,
                            ],
                            check=True,
                        )
        audit(args.out)
