"""Run the scalable pump certificate as an acceptance gate, including failed trials."""

import argparse
import gzip
import json
from dataclasses import asdict, replace
from time import perf_counter

import numpy as np

from .pump import Config
from .pump_certificate import guarded
from .pump_study import MARKS, OUT, diagnostics

DEFAULT = Config()
TRIALS = {
    "eight_precise": (
        replace(DEFAULT, n=8, cap=28, work=40, mesh=0.055, relative=0.15, seconds=190),
        0.125,
        2e-4,
        48,
    ),
    "eight_precise_fine": (
        replace(DEFAULT, n=8, cap=28, work=40, mesh=0.027, relative=0.15, seconds=190),
        0.125,
        2e-4,
        48,
    ),
    "thirtytwo_refined": (
        replace(
            DEFAULT,
            n=32,
            cap=10,
            work=14,
            order=2,
            iterations=2,
            mesh=0.15,
            relative=0.22,
            seconds=180,
        ),
        0.01,
        1e-2,
        36,
    ),
    "sixtyfour_short": (
        replace(
            DEFAULT,
            n=64,
            cap=6,
            work=8,
            opening=0.0001,
            order=2,
            iterations=2,
            mesh=0.15,
            relative=0.22,
            seconds=150,
        ),
        0.001,
        1e-2,
        16,
    ),
    "four": (DEFAULT, 16.0, 1e-3, 24),
    "four_fine": (replace(DEFAULT, mesh=0.035), 16.0, 1e-3, 24),
    "four_tight": (DEFAULT, 16.0, 1e-5, 24),
    "six": (
        replace(
            DEFAULT,
            n=6,
            cap=36,
            work=64,
            mesh=0.065,
            relative=0.13,
            max_dt=0.55,
            rtol=8e-5,
            seconds=250,
        ),
        36.0,
        1e-3,
        64,
    ),
    "six_fine": (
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
        1e-3,
        64,
    ),
    "eight": (
        replace(
            DEFAULT,
            n=8,
            cap=16,
            work=24,
            mesh=0.10,
            relative=0.22,
            max_dt=0.65,
            seconds=180,
        ),
        0.125,
        1e-2,
        40,
    ),
    "eight_long": (
        replace(
            DEFAULT,
            n=8,
            cap=16,
            work=24,
            mesh=0.10,
            relative=0.22,
            max_dt=0.65,
            seconds=180,
        ),
        16.0,
        1e-2,
        40,
    ),
    "sixteen": (
        replace(
            DEFAULT,
            n=16,
            cap=6,
            work=8,
            order=2,
            iterations=2,
            mesh=0.15,
            relative=0.30,
            seconds=150,
        ),
        0.125,
        1e-2,
        24,
    ),
    "thirtytwo": (
        replace(
            DEFAULT,
            n=32,
            cap=4,
            work=6,
            order=2,
            iterations=2,
            mesh=0.15,
            relative=0.30,
            seconds=150,
        ),
        0.01,
        1e-2,
        16,
    ),
}


ANCHOR_SPANS = {
    "six_window": 2.0,
    "six_window_fine": 2.0,
    "four_window": 1.0,
    "eight_window": 0.1,
    "thirtytwo_window": 0.004,
}
for new, old in (
    ("six_window", "six"),
    ("six_window_fine", "six_fine"),
    ("four_window", "four_tight"),
    ("eight_window", "eight_long"),
    ("thirtytwo_window", "thirtytwo_refined"),
):
    c, t, eps, work = TRIALS[old]
    TRIALS[new] = (
        replace(c, source_mode="hybrid") if new.startswith("six") else c,
        t,
        eps,
        work,
    )


ANCHOR_SPANS["six_diffusion"] = 3.0
TRIALS["six_diffusion"] = (
    replace(
        DEFAULT,
        n=6,
        cap=24,
        work=36,
        mesh=0.12,
        relative=0.15,
        max_dt=1.0,
        rtol=8e-5,
        seconds=560,
    ),
    36.0,
    0.002,
    48,
)


TRIALS["sixtyfour_schmidt"] = TRIALS["sixtyfour_short"]
TRIALS["thirtytwo_schmidt"] = TRIALS["thirtytwo_refined"]


ANCHOR_SPANS.update(six_diffusion_relaxed=3.0, six_diffusion_high=6.0)
medium, stop, _, work = TRIALS["six_diffusion"]
TRIALS["six_diffusion_relaxed"] = medium, stop, 0.005, work
TRIALS["six_diffusion_high"] = (
    replace(medium, cap=32, work=48, seconds=500),
    stop,
    0.001,
    64,
)


def study(name):
    c, stop, target, work = TRIALS[name]
    grid = sorted({s for s in MARKS if s <= stop} | {stop})
    path = []
    roots = []
    issue = None
    tick = perf_counter()
    try:
        for t, x, r in guarded(
            c,
            grid,
            target,
            work,
            anchor_span=ANCHOR_SPANS.get(name, 0.0),
            method=("schmidt" if name.endswith("schmidt") else "givens"),
        ):
            path.append(dict(t=t, **r))
            if x is not None:
                roots.append((x, path[-1]))
    except (TimeoutError, ArithmeticError, np.linalg.LinAlgError) as e:
        issue = str(e)
    elapsed = perf_counter() - tick
    tick = perf_counter()
    last = roots[-1][1]
    for x, p in roots:
        if c.n <= 6 or p["t"] in grid or p is last:
            d = diagnostics(x, p["t"], False)
            p.update(
                independent_lower=d["signed_lower"], independent_upper=d["signed_upper"]
            )
            if p["signed_upper"] + 3e-11 < d["signed_lower"]:
                raise AssertionError("certificate below independent lower bound")
    summary = {
        "case": name,
        "settings": asdict(c),
        "stop": stop,
        "target": target,
        "witness_work": work,
        "witness_method": "schmidt" if name.endswith("schmidt") else "givens",
        "anchor_span": ANCHOR_SPANS.get(name, 0.0),
        "reached": last["t"],
        "complete": last["t"] == stop,
        "issue": issue,
        "elapsed": elapsed,
        "offline_seconds": perf_counter() - tick,
        "accepted": len(roots) - 1,
        "rejected": sum(not p["accepted"] for p in path),
        "max_bound": max(p["signed_upper"] for _, p in roots),
        "independent_peak_upper": max(
            p["independent_upper"] for _, p in roots if "independent_upper" in p
        ),
        "certificate_seconds": sum(p.get("certificate_seconds", 0) for p in path),
    }
    OUT.mkdir(exist_ok=True)
    with gzip.open(OUT / ("pump_guard_" + name + ".json.gz"), "wt") as f:
        json.dump({"summary": summary, "path": path}, f, allow_nan=False)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=list(TRIALS))
    for name in parser.parse_args().cases:
        study(name)
