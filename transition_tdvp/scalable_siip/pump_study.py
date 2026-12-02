"""Reproduce connected pump paths and independent signed-error/compression checks."""

import argparse
import gzip
import json
import resource
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import matrix_to_mpo, tn

from ..coherent_long_time.pump import PumpRoot
from ..coherent_long_time.pump_schmidt import cut_lower_bound, schmidt_mpo
from ..root_only_certified.coherent_algebra import multiply
from ..vacuum_spatial_tdvp.observers import _dense_root, score
from ..vacuum_spatial_tdvp.pump_spatial import empty_dark
from ..vacuum_spatial_tdvp.pump_summary import cut_spectrum
from .pump import Config, evolve

OUT = Path(__file__).parent / "results"
MARKS = (
    0.0,
    0.001,
    1 / 256,
    0.01,
    0.125,
    0.5,
    1.0,
    2.0,
    4.0,
    8.0,
    16.0,
    32.0,
    36.0,
    64.0,
    128.0,
    256.0,
)
DEFAULT = Config()
CASES = {
    "six_resolved": (
        replace(
            DEFAULT,
            n=6,
            cap=36,
            work=64,
            mesh=0.065,
            relative=0.13,
            max_dt=0.55,
            rtol=8e-5,
            seconds=260,
        ),
        36.0,
    ),
    "six_resolved_fine": (
        replace(
            DEFAULT,
            n=6,
            cap=36,
            work=64,
            mesh=0.045,
            relative=0.13,
            max_dt=0.55,
            rtol=8e-5,
            seconds=300,
        ),
        36.0,
    ),
    "eight_resolved": (
        replace(DEFAULT, n=8, cap=28, work=40, mesh=0.055, relative=0.15, seconds=170),
        0.125,
    ),
    "eight_resolved_fine": (
        replace(DEFAULT, n=8, cap=28, work=40, mesh=0.027, relative=0.15, seconds=170),
        0.125,
    ),
    "eight_medium": (
        replace(
            DEFAULT,
            n=8,
            cap=16,
            work=24,
            mesh=0.10,
            relative=0.22,
            max_dt=0.65,
            seconds=250,
        ),
        16.0,
    ),
    "eight_medium_fine": (
        replace(
            DEFAULT,
            n=8,
            cap=16,
            work=24,
            mesh=0.065,
            relative=0.22,
            max_dt=0.65,
            seconds=250,
        ),
        16.0,
    ),
    "fixed4_8": (
        replace(
            DEFAULT, n=8, cap=4, work=6, order=2, iterations=2, mesh=0.15, relative=0.30
        ),
        0.125,
    ),
    "fixed4_16": (
        replace(
            DEFAULT,
            n=16,
            cap=4,
            work=6,
            order=2,
            iterations=2,
            mesh=0.15,
            relative=0.30,
        ),
        0.125,
    ),
    "fixed4_64": (
        replace(
            DEFAULT,
            n=64,
            cap=4,
            work=6,
            order=2,
            iterations=2,
            mesh=0.15,
            relative=0.30,
        ),
        0.125,
    ),
    "four_no_prior_matched": (replace(DEFAULT, predictor=False), 0.125),
    "four_no_prior_converged": (
        replace(DEFAULT, predictor=False, iterations=64),
        0.125,
    ),
    "six_resolved_finest": (
        replace(
            DEFAULT,
            n=6,
            cap=36,
            work=64,
            mesh=0.032,
            relative=0.13,
            max_dt=0.55,
            rtol=8e-5,
            seconds=380,
        ),
        36.0,
    ),
    "four_coarse": (DEFAULT, 16.0),
    "four_fine": (replace(DEFAULT, mesh=0.035), 16.0),
    "six_early": (replace(DEFAULT, n=6, cap=24, work=36, seconds=130), 0.125),
    "six_early_fine": (
        replace(DEFAULT, n=6, cap=24, work=36, mesh=0.025, seconds=130),
        0.125,
    ),
    "six_long": (
        replace(
            DEFAULT,
            n=6,
            cap=16,
            work=24,
            mesh=0.105,
            relative=0.23,
            max_dt=0.65,
            seconds=190,
        ),
        36.0,
    ),
    "six_long_fine": (
        replace(
            DEFAULT,
            n=6,
            cap=16,
            work=24,
            mesh=0.070,
            relative=0.23,
            max_dt=0.65,
            seconds=190,
        ),
        36.0,
    ),
    "eight_early": (
        replace(DEFAULT, n=8, cap=12, work=20, mesh=0.08, seconds=100),
        0.125,
    ),
    "eight_diffusion": (
        replace(
            DEFAULT,
            n=8,
            cap=4,
            work=6,
            order=2,
            iterations=2,
            mesh=0.24,
            relative=0.33,
            max_dt=1.5,
            seconds=120,
        ),
        64.0,
    ),
    "sixteen_early": (
        replace(
            DEFAULT,
            n=16,
            cap=6,
            work=8,
            order=2,
            iterations=2,
            mesh=0.15,
            relative=0.30,
            seconds=100,
        ),
        0.125,
    ),
    "thirtytwo_early": (
        replace(
            DEFAULT,
            n=32,
            cap=4,
            work=6,
            order=2,
            iterations=2,
            mesh=0.15,
            relative=0.30,
            seconds=100,
        ),
        0.125,
    ),
    "four_no_prior": (replace(DEFAULT, predictor=False, iterations=8), 0.125),
    "four_no_dark": (replace(DEFAULT, dark=False), 0.125),
    "four_no_trust": (replace(DEFAULT, trust=None), 0.125),
    "four_early": (DEFAULT, 0.125),
    "eight_no_dark": (
        replace(
            DEFAULT,
            n=8,
            cap=4,
            work=6,
            order=2,
            iterations=2,
            mesh=0.24,
            relative=0.33,
            max_dt=1.5,
            dark=False,
        ),
        2.0,
    ),
    "eight_dark": (
        replace(
            DEFAULT,
            n=8,
            cap=4,
            work=6,
            order=2,
            iterations=2,
            mesh=0.24,
            relative=0.33,
            max_dt=1.5,
        ),
        2.0,
    ),
}


# Compare equivalent projected-source evaluations before larger trajectories.
CASES.update(
    {
        "six_hybrid": (replace(CASES["six_resolved"][0], source_mode="hybrid"), 36.0),
        "six_hybrid_fine": (
            replace(CASES["six_resolved_fine"][0], source_mode="hybrid"),
            36.0,
        ),
        "eight_hybrid": (
            replace(
                CASES["eight_resolved"][0], work=80, source_mode="hybrid", seconds=260
            ),
            2.0,
        ),
    }
)


for n in (16, 32):
    CASES[f"diffusion{n}_fixed4"] = (
        replace(
            DEFAULT,
            n=n,
            cap=4,
            work=6,
            order=2,
            iterations=2,
            mesh=0.35,
            relative=0.30,
            max_dt=2.0,
            seconds=160,
        ),
        float(n * n),
    )


CASES["diffusion32_extended"] = (
    replace(CASES["diffusion32_fixed4"][0], seconds=360.0),
    1024.0,
)


def diagnostics(x, t, compression):
    cap = x.bond_dimension()
    d = score("pump", t, x, dense_limit=6, pump_cap=48)
    d = {
        k: v
        for k, v in d.items()
        if k in ("signed_upper", "signed_lower", "method", "reference_radius")
    }
    if compression:
        d["cut_floor"] = cut_lower_bound(cut_spectrum(x.n, t), cap) if t else 0.0
        if not t:
            d["achievable_upper"] = 0.0
        elif x.n <= 6:
            target = _dense_root("pump", x.n, t)
            ref = matrix_to_mpo(target, x.n)
            tr = tn.compress(ref, cap, tolerance=0.0, normalize=True)[0]
            d["achievable_upper"] = tn.distance(tr, ref)
        else:
            ref, c = schmidt_mpo(PumpRoot.vacuum(x.n).advance(t), cap)
            # Report a normalized reference train at the same bond.
            d["achievable_upper"] = c["signed_export_upper"] + abs(tn.norm(ref) - 1.0)
        # A one-sided projector tests support leakage of the stored signed tensor.
        d["dark_leakage"] = tn.distance(x, multiply(empty_dark(x.n), x))
    return d


def study(name):
    cfg, stop = CASES[name]
    grid = sorted({t for t in MARKS if t <= stop} | {stop})
    path = []
    states = []
    issue = None
    start = perf_counter()
    try:
        for t, x, r in evolve(cfg, grid):
            path.append(dict(t=t, bond=x.bond_dimension(), **r))
            states.append(x)
    except (ArithmeticError, TimeoutError, np.linalg.LinAlgError) as e:
        issue = str(e)
    elapsed = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1048576 if sys.platform == "darwin" else 1024
    )
    scoring = perf_counter()
    for i, (p, x) in enumerate(zip(path, states)):
        gridpoint = p["t"] in grid or i == len(path) - 1
        if cfg.n <= 6 or gridpoint:
            p.update(diagnostics(x, p["t"], gridpoint))
    scored = [p for p in path if "signed_upper" in p]
    summary = {
        "case": name,
        "settings": asdict(cfg),
        "requested": stop,
        "reached": path[-1]["t"],
        "issue": issue,
        "scored": (
            "every accepted endpoint"
            if len(scored) == len(path)
            else "physical checkpoints and last accepted"
        ),
        "peak_upper": max(p["signed_upper"] for p in scored),
        "peak_lower": max(p["signed_lower"] for p in scored),
        "endpoint_lower": scored[-1]["signed_lower"],
        "endpoint_upper": scored[-1]["signed_upper"],
        "steps": len(path) - 2,
        "elapsed": elapsed,
        "peak_rss_mib": rss,
        "offline_seconds": perf_counter() - scoring,
    }
    OUT.mkdir(exist_ok=True)
    with gzip.open(OUT / ("pump_" + name + ".json.gz"), "wt") as f:
        json.dump({"summary": summary, "path": path}, f, allow_nan=False)
    if name == "diffusion32_extended":
        # Persist restart-sized numerical cores even if an allocation or clock cap stops this trial.
        kept = sorted({0.0, cfg.opening, 0.125, path[-1]["t"]} & {r["t"] for r in path})
        packed = {"times": np.asarray(kept), "n": cfg.n}
        for row, root in zip(path, states):
            if row["t"] in kept:
                i = kept.index(row["t"])
                for j, core in enumerate(root.tensors):
                    packed[f"x{i}_{j}"] = core
        np.savez_compressed(OUT / "pump_diffusion32_roots.npz", **packed)
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=list(CASES))
    for case in parser.parse_args().cases:
        study(case)
