"""Follow-up grid. Extend to lower losses on late inputs, then length at fixed weak q."""

from .config import JOBS
from .grade import grade, path
from .run import launch
import sys


def design():
    for c in "abcd":
        for i, q in enumerate((0.00004, 0.000002)):
            yield f"low11{c}-{i}", dict(JOBS[f"g11{c}-0"], q=q, channel="low")
    for n in (13, 15, 17, 25, 33, 65):
        yield f"long{n}c", dict(JOBS[f"r{n}c"], q=0.00025, depth=5, channel="long")


EXTRA = dict(design())
if __name__ == "__main__":
    from ..interacting_scaling.probes.observe import initialize

    initialize()
    for i, (key, j) in enumerate(EXTRA.items()):
        if len(sys.argv) > 1 and not key.startswith(sys.argv[1]):
            continue
        launch(key, j, i)
        if not path(key).exists():
            grade(key, j)
