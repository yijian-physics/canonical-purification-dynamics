"""Frozen production lift on both meshes, with the published per-factor observer."""

from pathlib import Path
import sys
from . import schedules as grid

ARMS = ("sweep", "sweep_refined")


def identity():
    return dict(
        **grid.identity(),
        **{
            k: grid.old.sha(f.read_bytes())
            for k, f in {
                "worker": Path(__file__),
                "frozen": grid.HERE.parent / "frozen.sha256",
                "online": grid.HERE.parent / "solver.py",
            }.items()
        },
    )


def trial(i, arm, cache):
    from ..solver import Lift

    def make(n, _, y=None):
        return Lift(n, y=y)

    return grid.run(i, arm, cache, make, identity, grid.old.published.lift_step)


if __name__ == "__main__":
    _, cache, dest, arm, *extra = sys.argv
    assert arm in ARMS
    grid.collect(
        Path(cache), Path(dest), arm, int(extra[0]) if extra else None, trial, __spec__.name
    )
