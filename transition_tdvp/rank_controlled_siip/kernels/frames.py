"""Frozen physical equations. A fresh process per arm, single numerical thread."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import tracemalloc

import numpy as np
from ...adaptive_spatial_siip.transfer_scale import grid, scale_input
from ...compact_siip import (
    adaptive,
    scaling,
    stream,
    sweep_action,
    tiles,
    action,
    sweep_tiles,
    real_action,
    source,
)
from ...dynamical_markov.model import terms, generator, TC
from ...dynamical_markov.reference import root, rho
from ...general_offcritical import solver
from ...loss_siip import pump
from ...loss_siip.spin import supplied
from ...pump_scaling import kernels
from ...unified_siip.solver import SolverConfig

HERE = Path(__file__).resolve().parent
CASES = {
    # input grid row or negative system size, force index, tangent width, MINRES limit
    "small": (-7, 0, 2, 48),
    "tile": (-9, 0, 2, 48),
    "polarized": (11, 2, 2, 12),
    "two16": (15, 0, 2, 48),
    "one32": (17, 0, 1, 21),
    "two32": (17, 0, 2, 10),
    "one64": (18, 0, 1, 6),
    "two64": (18, 0, 2, 6),
}


def actions(name):
    methods = ["ref", "sweep"]
    if name == "small":
        methods.append("pivot")
    if name == "two16":
        methods.append("insertion")
    return methods


def hashes():
    return {
        str(p.relative_to(HERE.parents[1])): sha256(p.read_bytes()).hexdigest()
        for p in [
            Path(__file__),
            *[
                Path(m.__file__)
                for m in (
                    adaptive,
                    scaling,
                    stream,
                    sweep_action,
                    tiles,
                    action,
                    sweep_tiles,
                    real_action,
                    source,
                    solver,
                    pump,
                    kernels,
                )
            ],
        ]
    }


def fixture(name, folder):
    index, stop, width, _ = CASES[name]
    if index < 0:
        # Static operator probes only. No exact state goes to a time evolution.
        n = -index
        x = supplied(root(rho(n, 0.5, TC)), n, 40 if n == 7 else 80)
        z = adaptive.make_space(x)
        a = scaling.Tiled(z, x)
        b = a.source(tiles.Rails(list(generator(n, *terms(n, 0.5)))))
    else:
        y, times, g, _ = scale_input(grid()[index])
        if width == 1:
            x = kernels.round_root(adaptive.tt(y), grid()[index].cap, 5e-7)[0]
            b = pump.one_source(x, pump.OneSpace(x), source.FactorizedSource(g).cores)
        else:

            class Capture(scaling.Runner):
                def force(self, x, target=None):
                    if self.info["forces"] == stop:
                        self.frozen = x
                        raise StopIteration
                    return super().force(x, target)

            r = Capture(scaling.Policy(), None)
            r.accept(times[0], y)
            try:
                r.coupled(times, g)
            except StopIteration:
                pass
            x = r.frozen
            b = stream.project(x, adaptive.make_space(x), r.source)
    np.savez(folder / "fixture.npz", *x.tensors, b)


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def digest(xs):
    h = sha256()
    for a in xs:
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def run(name, method, folder):
    index, stop, width, limit = CASES[name]
    with np.load(folder / "fixture.npz") as data:
        *xs, b = data.values()
    x = adaptive.tt(xs)
    z = (pump.OneSpace if width == 1 else adaptive.make_space)(x)
    f = z.frame
    v = np.random.default_rng(421).standard_normal(z.dimension)
    h = digest([*x.tensors, *f.left.tensors, *f.right.tensors, *f.complements, b, v])
    cfg = SolverConfig(iterations=limit, rtol=2e-4 if width == 1 else 2e-5)
    baseline_peak = baseline_cache = 0
    if index >= 0 and width == 2:
        r = f.ranks
        widths = [h[-1].stop for h in f._cuts]
        baseline_peak = max(
            8 * 4 * max(r[j : j + 2]) * 2 * max(x.tensors[j].shape) * max(widths[j : j + 2])
            for j in range(f.n)
        )
        baseline_cache = sum(
            8 * 4 * r[j + 1] * 2 * len(x.tensors[j]) * widths[j] for j in range(1, f.n)
        )
    tracemalloc.start()
    start = perf_counter()
    if method == "sweep":
        a = sweep_action.SweepAction(z, x)
    elif method == "insertion":
        a = action.InsertionAction(z, x)
    elif index < 0:
        original = scaling.Tiled(z, x)
        a = sweep_tiles.Pivot(original) if method == "pivot" else original
    else:
        a = kernels.sylvester_action(z, x) if width == 1 else real_action.RealAction(z, x)
    setup = perf_counter() - start
    retained, setup_peak = tracemalloc.get_traced_memory()
    pivot = method == "pivot"
    lift = a.lift if pivot else lambda u: u
    read = a.read if pivot else lambda u: u
    value = read(a(lift(v)))
    times = []

    def apply(w):
        if scaling.rss() >= 2048:
            raise ArithmeticError("RSS limit")
        tick = perf_counter()
        y = a(w)
        times.append(perf_counter() - tick)
        return y

    tick = perf_counter()
    answer, log = solver.solve(apply, lift(b), config=cfg)
    answer = read(answer)
    check_s = 0.0
    if pivot:
        t = perf_counter()
        log["relative_residual"] = relative(original(answer), b)
        check_s = perf_counter() - t
        log["residual"] = log["relative_residual"] * np.linalg.norm(b)
        log["converged"] = log["relative_residual"] <= cfg.rtol
    cost = perf_counter() - tick
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss = scaling.rss()
    if method == "ref":
        np.savez(folder / "baseline.npz", value, answer)
        error = deviation = 0.0
    else:
        with np.load(folder / "baseline.npz") as data:
            old, sol = data.values()
        error = relative(value, old)
        deviation = relative(answer, sol)
    print(
        name,
        method,
        setup,
        cost,
        rss,
        error,
        deviation,
        log["iterations"],
        log["relative_residual"],
        flush=True,
    )
    record = dict(
        name=name,
        method=method,
        n=x.n,
        width=width,
        force=stop,
        ranks=list(f.ranks),
        dimension=z.dimension,
        hash=h,
        rtol=cfg.rtol,
        limit=limit,
        setup_s=setup,
        setup_peak_bytes=setup_peak,
        cache=getattr(a, "cache_bytes", None),
        scratch=getattr(a, "scratch_bytes", None),
        retained_bytes=retained,
        traced_bytes=peak,
        rss_mib=rss,
        times=times,
        solve_s=cost,
        original_check_s=check_s,
        product_relative=error,
        answer_relative=deviation,
        baseline_peak=baseline_peak,
        baseline_cache=baseline_cache,
        **log,
    )
    (folder / "result.json").write_text(
        json.dumps(record, default=lambda v: v.item(), allow_nan=False)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "frames")
    p.add_argument("--worker", nargs=3)
    p.add_argument("cases", nargs="*")
    args = p.parse_args()
    if args.worker:
        name, mode, path = args.worker
        folder = Path(path)
        if mode == "fixture":
            fixture(name, folder)
        else:
            run(name, mode, folder)
        return
    args.out.mkdir(exist_ok=True, parents=True)
    for name in args.cases or CASES:
        rows = []
        path = args.out / (name + ".json")
        if path.exists():
            raise FileExistsError(path)
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ["fixture", *actions(name)]:
                subprocess.run(
                    [sys.executable, "-m", __spec__.name, "--worker", name, mode, tmp], check=True
                )
                if mode != "fixture":
                    rows.append(json.loads((Path(tmp) / "result.json").read_text()))
        assert all(r["hash"] == rows[0]["hash"] for r in rows)
        path.write_text(json.dumps(dict(hashes=hashes(), rows=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
