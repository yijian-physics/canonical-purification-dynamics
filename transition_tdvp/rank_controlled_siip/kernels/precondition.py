"""Cold-start comparison of positive pinching against plain scaling.MINRES."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ...adaptive_spatial_siip import crossing
from ...compact_siip import adaptive, scaling, sweep_solve
from . import pinched, frames

OUT = frames.HERE / "pinching"
ARMS = ("control", "metric")


def hashes():
    sources = [__file__, pinched.__file__, sweep_solve.__file__, crossing.__file__]
    return {
        **frames.hashes(),
        **{
            str(f.relative_to(frames.HERE.parents[1])): frames.sha256(f.read_bytes()).hexdigest()
            for f in map(Path, sources)
        },
    }


def compare(n, folder):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        frames.fixture("small" if n == 7 else "tile", d)
        with np.load(d / "fixture.npz") as data:
            *xs, b = data.values()
    x = adaptive.tt(xs)
    z = adaptive.make_space(x)
    cfg = scaling.SolverConfig(iterations=48, rtol=2e-5)
    key = frames.digest(
        [*x.tensors, *z.frame.left.tensors, *z.frame.right.tensors, *z.frame.complements, b]
    )
    rows = []
    for mode in ARMS:
        start = perf_counter()
        a = scaling.Tiled(z, x)
        setup = perf_counter() - start
        start = perf_counter()
        if mode == "control":
            v, log = scaling.solve(a, b, config=cfg)
        else:
            v, log = pinched.solve(a, b, cfg)
        cost = perf_counter() - start
        unshifted = frames.relative(a(v), b)
        print(n, mode, cost, log["iterations"], unshifted, flush=True)
        rows.append(
            dict(
                n=n,
                method=mode,
                setup_s=setup,
                solve_s=cost,
                dimension=z.dimension,
                hash=key,
                unshifted=unshifted,
                rtol=cfg.rtol,
                **log,
            )
        )
    crossing.save(folder / f"probe{n}.csv", rows)


def path(mode, folder):
    """Use the published adapter and original A+B limits, no join timing here."""
    actions = []
    records = []

    class Observed(scaling.Tiled):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            actions[:] = [self]

    cold = scaling.solve

    def measured(apply, b, initial=None, config=None):
        assert initial is None and len(actions) == 1
        t = perf_counter()
        if mode == "metric":
            result, log = pinched.solve(actions[0], b, config, apply=apply)
        else:
            result, log = cold(apply, b, config=config)
        records.append(dict(dim=len(b), rtol=config.rtol, seconds=perf_counter() - t, **log))
        actions.clear()
        return result, log

    with (
        patch.object(adaptive, "evolve", scaling.evolve),
        patch.object(adaptive, "expose", scaling.expose),
        patch.object(scaling, "Tiled", Observed),
        patch.object(scaling, "solve", measured),
    ):
        s = crossing.candidate(
            7, 0.5, scaling.Policy(), "pinch", 0, 1.2, 360, False, 9.0, folder, 0
        )
    assert s["corrected"] == len(records)
    crossing.save(folder / "equations.csv.gz", records)
    (folder / "driver.json").write_text(
        json.dumps(dict(method=mode, sources=hashes()), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--worker", choices=ARMS)
    p.add_argument("--probe", type=int, choices=(7, 9))
    args = p.parse_args()
    if args.worker:
        path(args.worker, args.out / args.worker)
    elif args.probe:
        compare(args.probe, args.out)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        for flag, seq in (("--probe", ("7", "9")), ("--worker", ARMS)):
            for val in seq:
                subprocess.run(
                    [sys.executable, "-m", __spec__.name, flag, val, "--out", str(args.out)],
                    check=True,
                )
