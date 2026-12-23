"""A fixed 6/8 bridge control. Factor a fitting marginal across a unit bond if present."""

import argparse
import json
from pathlib import Path
import threading
from unittest.mock import patch
import numpy as np

from ...adaptive_spatial_siip.crossing import save
from ...local_lift_comparison import core
from ...scaling_adaptive_siip.cross import watchdog
from . import prepare
from .geometry import DATA, KEY
from .join import trial

_original = core.physical_marginal


def marginal(state, start, width):
    end = start + width
    candidates = [j for j in range(start + 1, end) if state.tensors[j - 1].shape[-1] == 1]
    if not candidates:
        return _original(state, start, width)
    pivot = min(candidates, key=lambda j: abs(j - start - width / 2))
    a = _original(state, start, pivot - start)
    b = _original(state, pivot, end - pivot)
    return np.kron(a, b) / np.trace(a).real


def run(out, cache, n):
    folder = out / "wide" / str(n)
    rows, steps = [], []
    with (
        patch.object(core, "physical_marginal", marginal),
        patch.object(prepare, "policy", lambda arm, n: dict(w=6, r=8, cap=32)),
    ):
        for producer in ("exact", "legacy", "ranked"):
            for t in KEY:
                row, trace = trial(cache, out, n, producer, "legacy", t)
                rows.append(row)
                steps.extend(dict(**r, producer=producer) for r in trace)
                print(n, producer, t, row["upper"], row["join_s"], row["rss"], flush=True)
                save(folder / "summary.csv", rows)
                save(folder / "steps.csv.gz", steps)
        (folder / "meta.json").write_text(
            json.dumps(prepare.identify("legacy", 2 * n), indent=2) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=DATA)
    a = parser.parse_args()
    threading.Thread(target=watchdog, daemon=True).start()
    run(a.out, a.cache, a.n)
