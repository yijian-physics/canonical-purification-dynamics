"""Replay the previous late instability and dark-mode leakage, without changing old data."""

import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from ..vacuum_spatial_tdvp.pump_audit import load
from ..vacuum_spatial_tdvp.pump_spatial import run, moments_sweep
from ..vacuum_spatial_tdvp.observers import score

BASE = Path(__file__).parent / "results" / "pump"
OLD = Path(__file__).parents[1] / "vacuum_spatial_tdvp" / "results" / "pump"


def main():
    rows = []
    for suffix in ("", "_trust0.25"):
        case = "n4_chi16_k8_ds0.09_open0.001_t64_exact" + suffix
        source = json.loads((OLD / (case + ".json")).read_text())
        t0 = perf_counter()
        points = list(
            run(
                4,
                16,
                [a["t"] for a in source["events"]],
                ds=0.09,
                corrections=8,
                exact=True,
                trust=0.25 if suffix else None,
            )
        )
        elapsed = perf_counter() - t0
        for t, x, event in points[-2:]:
            signed = score("pump", t, x)["signed_actual"]
            ref = next(a for a in source["events"] if a["t"] == t)["signed_actual"]
            if abs(ref - signed) > 1e-7:
                raise ArithmeticError("prior stress replay disagrees")
            rows.append(
                dict(
                    case=case,
                    kind="fresh evolution",
                    n=4,
                    t=t,
                    archived_signed=ref,
                    reproduced_signed=signed,
                    dark_occupation=None,
                    evolution_seconds=elapsed,
                )
            )
    for n in (8, 16, 24, 32):
        keys = list(OLD.glob(f"n{n}_chi8_k6_ds0.09_open0.001_t16_exact*.npz"))
        for path in keys:
            with np.load(path) as archive:
                if 16.0 not in archive["times"]:
                    continue
                ind = int(
                    archive["indices"][np.flatnonzero(archive["times"] == 16.0)[0]]
                )
            x = load(path, ind)
            c, _ = moments_sweep(x)
            d = (-1.0) ** np.arange(n) / np.sqrt(n)
            s = score("pump", 16.0, x, pump_cap=96)["signed_upper"]
            ref = json.loads(path.with_suffix(".json").read_text())["events"][-1][
                "signed_upper"
            ]
            if abs(ref - s) > 1e-8:
                raise ArithmeticError("archived score replay disagrees")
            rows.append(
                dict(
                    case=path.stem,
                    kind="archive replay",
                    n=n,
                    t=16.0,
                    archived_signed=ref,
                    reproduced_signed=s,
                    dark_occupation=float(d @ c @ d),
                    evolution_seconds=None,
                )
            )
    with (BASE / "baseline.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
