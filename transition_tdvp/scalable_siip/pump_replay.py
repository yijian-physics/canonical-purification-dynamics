"""Recreate and archive representative stored physical roots independently of scoring."""

import gzip
import json

import numpy as np

from .pump import Config, evolve
from .pump_study import MARKS, OUT, diagnostics


def main():
    receipts = []
    for name in ("four_fine", "thirtytwo_early"):
        with gzip.open(OUT / ("pump_" + name + ".json.gz"), "rt") as f:
            record = json.load(f)
        s = record["summary"]
        cfg = Config(**s["settings"])
        stop = s["requested"]
        points = {float(t["t"]): t for t in record["path"]}
        kept = sorted({0.0, cfg.opening, 0.125, stop} | ({1.0} if stop >= 1 else set()))
        packed = {"times": np.asarray(kept), "n": cfg.n}
        for t, x, _ in evolve(cfg, sorted({p for p in MARKS if p <= stop} | {stop})):
            if t not in kept:
                continue
            i = kept.index(t)
            for j, v in enumerate(x.tensors):
                packed[f"x{i}_{j}"] = v
            d = diagnostics(x, t, False)
            diff = max(
                abs(d[k] - points[t][k]) for k in ("signed_lower", "signed_upper")
            )
            if diff > 3e-8:
                raise ValueError(f"root replay differs by {diff} at {t}")
            receipts.append(
                {
                    "case": name,
                    "t": t,
                    "bond": x.bond_dimension(),
                    "max_score_discrepancy": diff,
                }
            )
        np.savez_compressed(OUT / ("pump_replay_" + name + ".npz"), **packed)
    (OUT / "pump_replay.json").write_text(json.dumps(receipts, indent=2) + "\n")


if __name__ == "__main__":
    main()
