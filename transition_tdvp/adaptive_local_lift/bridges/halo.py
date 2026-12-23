"""Post-freeze diagnostic. Change only the halo on fixed adaptive half-chain outputs."""

import argparse
import json
from pathlib import Path
import threading
from unittest.mock import patch

from ...adaptive_spatial_siip.crossing import save
from ...local_lift_comparison import core
from ...scaling_adaptive_siip.cross import watchdog
from . import prepare
from .geometry import DATA, KEY
from .join import trial
from .wide import marginal

DIAGNOSTIC = (*KEY, 0.01, 0.2)


def run(out, cache, n, r):
    folder = out / "halo" / f"{n}-{r}"
    rows, steps = [], []
    with (
        patch.object(core, "physical_marginal", marginal),
        patch.object(prepare, "policy", lambda arm, n: dict(w=6, r=r, cap=32)),
    ):
        for t in DIAGNOSTIC:
            row, trace = trial(cache, out, n, "adaptive", "legacy", t)
            rows.append(row)
            steps.extend(trace)
            print(n, r, t, row["upper"], row["join_s"], row["rss"], flush=True)
            save(folder / "summary.csv", rows)
            save(folder / "steps.csv.gz", steps)
        (folder / "meta.json").write_text(
            json.dumps(prepare.identify("legacy", 2 * n), indent=2) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int)
    parser.add_argument("r", type=int, choices=(6, 8))
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=DATA)
    a = parser.parse_args()
    threading.Thread(target=watchdog, daemon=True).start()
    run(a.out, a.cache, a.n, a.r)
