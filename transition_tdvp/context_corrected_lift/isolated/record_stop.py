"""Record failures before any gate is returned. Preserve the sole accepted input."""

from pathlib import Path
import sys, traceback
from unittest.mock import patch
from . import campaign as worker

invoke = worker.run


def instrument(arm, y, j, ops):
    start = worker.clock()
    try:
        return invoke(arm, y, j, ops)
    except worker.np.linalg.LinAlgError as e:
        elapsed = worker.clock() - start
        frames = traceback.extract_tb(e.__traceback__)
        assert arm in ("single", "combined") and any(a.name == "fit_unfolded" for a in frames)
        w = min(len(y) - 1, 4)
        r = w if arm == "single" else min(len(y) - 1, 6)
        log = dict(
            seconds=elapsed,
            status=str(e),
            rss=worker.old.rss(),
            width=w,
            r=r,
            off=worker.old.solver.start(len(y), j, 2, r),
            left=worker.old.solver.start(len(y), j, 2, w),
            exception=[(Path(a.filename).name, a.lineno, a.name) for a in frames],
            recorder=worker.old.sha(Path(__file__).read_bytes()),
        )
        return [(0.0, y)], log, None, None


if __name__ == "__main__":
    out, shard, parts = sys.argv[1:]
    with patch.object(worker, "run", instrument):
        worker.worker(Path(out), int(shard), int(parts))
