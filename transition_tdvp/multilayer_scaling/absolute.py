"""Single-factor residual ablation, isolated process. This arm alone uses atol."""

from dataclasses import replace
import sys
import numpy as np
from . import worker
from .config import read, TEMP
from ..compact_siip import ranked

TOL = 1e-7


def absolute(fn):
    def solve(a, b, config, **kw):
        rel = min(0.99, TOL / max(np.linalg.norm(b), 1e-30))
        return fn(a, b, config=replace(config, rtol=rel), **kw)

    return solve


if __name__ == "__main__":
    worker.initialize()
    key, m, r, pos = sys.argv[1:]
    assert m == "siip"
    ranked.scaling.solve = absolute(ranked.scaling.solve)
    ranked.sweep_tiles.solve = absolute(ranked.sweep_tiles.solve)
    worker.run(key, m, int(r), int(pos), read(TEMP / "requests" / (key + "-" + m + ".json")))
