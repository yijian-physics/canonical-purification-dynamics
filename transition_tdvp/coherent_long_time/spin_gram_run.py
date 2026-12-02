"""Reproduce the S120 factor-only solver and global residual benchmarks."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import numpy as np
from .spin_gram import gram_solve
from .spin_run import dense_score, worker_peak_bytes

OUT = Path(__file__).parent / "results" / "spin_gram"


def specs():
    for n, t in (
        (4, 0.02),
        (4, 0.1),
        (8, 0.1),
        (8, 0.5),
        (8, 1.0),
        (16, 0.5),
        (16, 1.0),
        (32, 0.5),
        (32, 1.0),
        (64, 1.0),
        (64, 2.0),
        (128, 2.0),
        (256, 2.0),
        (256, 4.0),
    ):
        for degree, cap, v in ((12, 6, 8), (24, 10, 10), (32, 12, 12)):
            yield n, t, degree, cap, v, 1.0
        if n <= 64 and t <= 1.0:
            for window in (0.6, 0.8):
                yield n, t, 32, 12, 12, window
    for n, t in ((8, 0.5), (16, 0.5), (32, 1.0), (64, 1.0), (128, 2.0), (256, 2.0)):
        yield n, t, 48, 16, 16, 1.0


def run(spec):
    n, t, degree, cap, v, w = spec
    name = f"N{n}_t{t:g}_k{degree}_D{cap}_V{v}_w{w:g}"
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / (name + ".json")
    save_factor = (n, t, degree, cap, w) in (
        (8, 0.5, 32, 12, 1.0),
        (32, 1.0, 32, 12, 1.0),
        (32, 1.0, 48, 16, 1.0),
        (128, 2.0, 24, 10, 1.0),
        (256, 2.0, 32, 12, 1.0),
        (256, 2.0, 48, 16, 1.0),
    )
    archive = OUT / (name + ".npz")
    if p.exists() and (not save_factor or archive.exists()):
        return json.loads(p.read_text())
    g = gram_solve(n, t, degree, cap, v, w)
    rec = g.audit
    if n <= 8:
        rec.update(dense_score(n, t, g.cores()))
    rec["worker_peak_bytes"] = worker_peak_bytes()
    if save_factor:
        np.savez_compressed(
            archive,
            normalization=g.normalization,
            representation="gram",
            **{f"site_{i}": a for i, a in enumerate(g.factor)},
        )
    p.write_text(json.dumps(rec, allow_nan=False, indent=2) + "\n")
    return rec


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    with ProcessPoolExecutor(p.parse_args().workers) as pool:
        for r in pool.map(run, specs()):
            print(r["n"], r["t"], r["cp_bound"], flush=True)
