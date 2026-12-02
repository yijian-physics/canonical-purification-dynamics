"""Execute root-only target selection and score the small-system subset offline."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .spin_positive import select, GramRoot
from .spin_run import dense_score, worker_peak_bytes

OUT = Path(__file__).parent / "results" / "spin_targets"


def run(spec):
    n, t, eps, positive = spec
    name = f"N{n}_t{t:g}_e{eps:g}_psd{int(positive)}"
    p = OUT / (name + ".json")
    OUT.mkdir(parents=True, exist_ok=True)
    if p.exists():
        return json.loads(p.read_text())
    start = perf_counter()
    value, rec = select(n, t, eps, require_positive=positive)
    rec.update(wall=perf_counter() - start, require_positive=positive)
    if n <= 8:
        rec.update(
            dense_score(n, t, value.cores() if isinstance(value, GramRoot) else value)
        )
    if (n, t, eps, positive) in (
        (32, 1.0, 0.001, True),
        (64, 2.0, 1e-4, True),
        (128, 2.0, 0.001, True),
        (256, 4.0, 1e-4, True),
        (256, 2.0, 0.001, True),
    ):
        arrays = value.factor if isinstance(value, GramRoot) else value
        np.savez_compressed(
            OUT / (name + ".npz"),
            **{f"site_{i}": a for i, a in enumerate(arrays)},
            normalization=value.normalization if isinstance(value, GramRoot) else 1.0,
            representation="gram" if isinstance(value, GramRoot) else "physical root",
        )
    rec["worker_peak_bytes"] = worker_peak_bytes()
    p.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
    return rec


def specs():
    for n, t in (
        (4, 0.02),
        (8, 0.5),
        (8, 1.0),
        (16, 0.5),
        (16, 1.0),
        (32, 1.0),
        (32, 2.0),
        (64, 2.0),
        (128, 2.0),
        (256, 2.0),
        (256, 4.0),
        (256, 8.0),
        (256, 32.0),
    ):
        for eps in (0.001, 0.0001):
            for positive in (False, True):
                yield n, t, eps, positive


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        for rec in pool.map(run, specs()):
            print(
                rec["n"], rec["t"], rec["require_positive"], rec["cp_bound"], flush=True
            )
