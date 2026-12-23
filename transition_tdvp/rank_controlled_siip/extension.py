"""Equal-budget spatial extension through 11 sites with an independent observer."""

import argparse
from pathlib import Path
from unittest.mock import patch
import sys
import threading
import numpy as np
from ..adaptive_spatial_siip import crossing as c
from ..adaptive_spatial_siip.crossing_reference import metrics
from ..compact_siip import adaptive, scaling, ranked
from ..scaling_adaptive_siip import cross
from .reference import score, kind


def observer(y, V, t, k=-1, u=0.0, det=False, finish=False):
    assert V == 0.5
    done = max(0, k + int(finish))
    probability = -0.5 * np.expm1(-2 * u) if k >= 0 and not finish else 0.0
    if det and not finish:
        probability = 1 - probability
    raw, margin = score(y, t, done, probability)
    drift, skew = metrics(y)
    return dict(
        error=raw,
        delta=margin + 2e-6,
        quality=kind(len(y), t),
        drift=drift,
        skew=skew,
        negative="",
        pair_error="",
        bond=max(z.shape[-1] for z in y),
    )


def run(arm, out):
    solver = scaling if arm == "base" else ranked
    path = out / arm / "eleven"
    path.mkdir(parents=True, exist_ok=False)
    threading.Thread(target=cross.watchdog, daemon=True).start()
    sys.addaudithook(cross.guard_archive)
    with (
        patch.object(c, "score", observer),
        patch.multiple(adaptive, evolve=solver.evolve, expose=solver.expose),
    ):
        summary = c.candidate(
            11, 0.5, solver.Policy(), "extension", 0, 1.2, 180.0, False, 9.0, path, 0
        )
    import json

    (path / "run.json").write_text(
        json.dumps(dict(solver=solver.__name__, files=cross.sources(), rss=c.rss()), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["base", "new"])
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.arm, a.out)
