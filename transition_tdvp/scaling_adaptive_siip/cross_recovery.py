"""Salvage only scored stress states after a failed CSV writer. Never used in a pass."""

import argparse
from pathlib import Path
import numpy as np

from .cross import ROOT
from ..adaptive_spatial_siip.crossing import save
from ..adaptive_spatial_siip.crossing_pair import digest
from ..adaptive_spatial_siip.crossing_reference import score


def recover(cache):
    rows = []
    for i in range(len(list(cache.glob("a_*.npz")))):
        with np.load(cache / f"a_{i}.npz") as f:
            t = float(f["t"])
            y = [f[f"arr_{j}"] for j in range(17)]
        row = score(y, 0.5, t)
        rows.append(dict(index=i, t=t, digest=digest([(t, y)]), **row))
    assert rows[0]["t"] == 0 and all(x["t"] < y["t"] for x, y in zip(rows, rows[1:]))
    save(ROOT / "cross_static" / "interrupted_cache.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    recover(p.parse_args().cache)
