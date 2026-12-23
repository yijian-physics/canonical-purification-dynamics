"""Cross-check post-normalization of the supplementary replay on the saved tensors."""

import argparse, json
from pathlib import Path
import numpy as np
from . import run, observer
from ...adaptive_spatial_siip.crossing import save

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    cache = p.parse_args().cache
    records = json.loads((HERE / "probe64.json").read_text())["data"]
    rows = []
    for r in records:
        for x in r["rows"]:
            i = x["i"]
            with np.load(cache / f"{r['arm']}_{i}.npz") as f:
                y = [f[f"arr_{j}"] for j in range(64)]
            assert run.inputs(y) == x["state"]
            drift = abs(1 - observer.ts.tn.norm(observer.ts.mpo(y)))
            rows.append(dict(arm=r["arm"], i=i, state=x["state"], drift=drift))
    save(HERE / "norms.csv", rows)


if __name__ == "__main__":
    main()
