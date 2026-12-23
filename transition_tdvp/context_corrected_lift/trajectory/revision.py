"""Repeat every job involving the revised feedback rule. Preserve the first freeze."""

import argparse
from functools import partial
from pathlib import Path
import subprocess
import sys

from . import campaign as sim
from . import audit as scoring

OUT = sim.ROOT / "revision" / "data"
ORIGINAL_IDENTITY = sim.identity
ORIGINAL_CREATE = sim.create


def affected(producer, method):
    return producer in ("combined", "correction") or method == "combined"


def identity(new):
    from .. import feedback

    assert new
    return dict(
        **ORIGINAL_IDENTITY(True),
        feedback=sim.sha(Path(feedback.__file__).read_bytes()),
        revision=sim.sha(Path(__file__).read_bytes()),
    )


def create(n, arm, y=None):
    if arm in ("combined", "correction"):
        from ..feedback import Revised

        return Revised(n, y=y, mode=arm)
    return ORIGINAL_CREATE(n, arm, y=y)


def choose(data, i, producer, method, original):
    if affected(producer, method):
        return scoring.load(data, i, producer, method, identity=identity)
    return scoring.load(original, i, producer, method)


def audit(data=OUT, original=sim.OUT, write=True):
    return scoring.audit(data, write=write, loader=partial(choose, original=original))


def main():
    if "--method" in sys.argv:
        # A dedicated child process uses the same campaign code and timing
        # boundaries. Only its factory and provenance fields differ.
        sim.identity = identity
        sim.create = create
        sim.main()
        return
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--original", type=Path, default=sim.OUT)
    p.add_argument("--case", type=int, choices=range(len(sim.CASES)))
    args = p.parse_args()
    if args.cache is None:
        audit(args.out, args.original)
        return
    assert args.out.resolve() != args.original.resolve()
    cases = range(len(sim.CASES)) if args.case is None else [args.case]
    for phase in ("prep", "swaps"):
        for idx in cases:
            for arm in sim.ARMS if idx % 2 == 0 else sim.ARMS[::-1]:
                cache = args.cache if arm in sim.BASE else args.cache / "revision"
                for method in ("own",) if phase == "prep" else sim.consumers(arm):
                    if not affected(arm, method):
                        continue
                    if not (args.out / f"{idx}-{arm}-{method}.json.gz").exists():
                        subprocess.run(
                            [
                                sys.executable,
                                "-Bu",
                                "-m",
                                __package__ + ".revision",
                                str(cache),
                                "--out",
                                str(args.out),
                                "--case",
                                str(idx),
                                "--producer",
                                arm,
                                "--method",
                                method,
                            ],
                            check=True,
                        )


if __name__ == "__main__":
    main()
