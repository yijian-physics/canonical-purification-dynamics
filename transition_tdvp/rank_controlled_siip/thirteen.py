"""Matched 13-spin stress comparison, keeping the original stage and layer sequence."""

import argparse
from pathlib import Path
from unittest.mock import patch
import sys
import threading
import json
from ..adaptive_spatial_siip import crossing as c
from ..adaptive_spatial_siip.crossing_reference import metrics
from ..compact_siip import adaptive, scaling, ranked
from ..scaling_adaptive_siip import cross
from .reference import coupled, basis
from .extension import observer


def observe(y, V, t, k=-1, u=0.0, det=False, finish=False):
    if k >= 0 or t <= 0.04 or t > 0.2:
        return observer(y, V, t, k, u, det, finish)
    z, info = coupled.certify(6, t)
    raw = coupled.chain_distance(y, basis.embed(z))
    drift, skew = metrics(y)
    return dict(
        error=raw,
        delta=info["radius"] + 2e-6,
        quality="coupled Taylor",
        drift=drift,
        skew=skew,
        negative="",
        pair_error="",
        bond=max(z.shape[-1] for z in y),
    )


def run(arm, out):
    solver = scaling if arm == "base" else ranked
    path = out / arm / "thirteen"
    path.mkdir(parents=True, exist_ok=False)
    threading.Thread(target=cross.watchdog, daemon=True).start()
    sys.addaudithook(cross.guard_archive)
    with (
        patch.object(c, "score", observe),
        patch.multiple(adaptive, evolve=solver.evolve, expose=solver.expose),
    ):
        c.candidate(13, 0.5, solver.Policy(), "extension", 0, 1.2, 180.0, False, 9.0, path, 0)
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
