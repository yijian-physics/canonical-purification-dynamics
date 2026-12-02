"""Benchmark a physical opening and a finite-difference seed for projected TDVP."""

import argparse
from copy import copy
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from ..pump_scaling.representation import score
from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from .pump import Pump


class OpeningSeed:
    """Supply a physical force guess at the first smooth stage after opening."""

    def __init__(
        self, model, opening_time, first_force, scale_seed=False, extrapolate=False
    ):
        self.model = model
        self.opening_time = opening_time
        self.first_force = first_force
        self.scale_seed = scale_seed or extrapolate
        self.extrapolate = extrapolate

    def __getattr__(self, key):
        return getattr(self.model, key)

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        seeded = (
            prior is None
            and np.isclose(t, self.opening_time, rtol=2e-14, atol=0.0)
            and self.first_force is not None
        )
        incoming = prior
        ratio = 0.0
        if seeded:
            prior = self.first_force
        elif self.scale_seed and prior is not None:
            s, previous_s = np.sqrt(t), np.sqrt(prior.slope_time)
            prior = self.model.scale(incoming, previous_s / s)
            older = getattr(incoming, "previous_slope", None)
            if (
                self.extrapolate
                and older is not None
                and s > previous_s > np.sqrt(older.slope_time)
            ):
                older_s = np.sqrt(older.slope_time)
                ratio = min(1.0, (s - previous_s) / (previous_s - older_s))
                prior = self.model.add(
                    self.model.scale(prior, 1 + ratio), older, -ratio * older_s / s
                )
        force, info = self.model.force(x, t, cap, work, solver_cfg, prior)
        if self.scale_seed:
            force.slope_time = t
            if self.extrapolate and incoming is not None:
                older = copy(incoming)
                older.previous_slope = None
                force.previous_slope = older
        info["opening_seed"] = bool(seeded)
        info["secant_ratio"] = ratio
        return force, info


def run(
    tag,
    n=12,
    h=0.02,
    horizon=1.0,
    cap=16,
    iters=96,
    rtol=1e-5,
    atol=2e-4,
    seconds=180.0,
    seed=True,
    scale=False,
    extrapolate=False,
):
    if not (0 < h < horizon):
        raise ValueError("opening duration must lie inside horizon")
    model = Pump(n=n)
    cfg = Config(
        cap=cap,
        max_cap=cap,
        opening=h,
        adaptive_bond=False,
        work_factor=2,
        step=min(0.02, h / 2),
        max_dt=0.5,
        atol=atol,
        reuse_endpoint_force=True,
        positivity_tol=0.01,
        solver=SolverConfig(iterations=iters, rtol=rtol),
        seconds=seconds,
    )
    rows = []
    evolution = checking = 0.0
    clocks = {s for s in (0.0, 1e-4, 0.001, 0.01, 0.02, 0.05) if s < h} | {h}
    secant_t = 0.9 * h
    if seed:
        clocks.add(secant_t)
    first_force = earlier = None
    for t in sorted(clocks):
        tick = perf_counter()
        if t:
            x, meta = model.open(t, cap, 2 * cap)
        else:
            x, meta = model.initial(), {}
        if seed and t == secant_t:
            earlier = x
        if seed and t == h:
            # dX/ds from a backward secant, with s=sqrt(t). Convert at the
            # endpoint to the physical force used in the Sylvester equation.
            ds = np.sqrt(h) - np.sqrt(secant_t)
            first_force = model.scale(
                model.add(x, earlier, -1.0), 1 / (2 * np.sqrt(h) * ds)
            )
        evolution += perf_counter() - tick
        tick = perf_counter()
        bound = score(x, t, model.gamma, target=0.01)
        checking += perf_counter() - tick
        rows.append(
            dict(
                t=t,
                accepted=True,
                kind="initial" if t == 0 else "physical opening sample",
                opening=meta,
                score=bound,
                bond=x.bond_dimension(),
                stages=[],
            )
        )
    model = OpeningSeed(model, h, first_force, scale, extrapolate)
    iterator = iter(
        evolve(
            model,
            horizon,
            cfg,
            initial=x,
            start_time=h,
            checkpoints=[s for s in (0.125, 0.5, 1, 2, 4) if h < s <= horizon],
        )
    )
    checkpoint_dir = Path(__file__).parent / "results"
    checkpoint_dir.mkdir(exist_ok=True)
    while True:
        tick = perf_counter()
        try:
            t, x, row = next(iterator)
        except StopIteration:
            break
        evolution += perf_counter() - tick
        if row["kind"] == "restart":
            continue
        row = dict(row, t=t)
        if row["accepted"]:
            tick = perf_counter()
            row["score"] = score(x, t, model.gamma, target=0.01)
            if t in (1.0, 4.0):
                np.savez_compressed(
                    checkpoint_dir / f"opening_{tag}_t{t:g}.npz",
                    t=t,
                    n=n,
                    **{f"core{j}": a for j, a in enumerate(x.tensors)},
                )
                print(
                    json.dumps(
                        dict(
                            tag=tag,
                            t=t,
                            upper=row["score"]["upper"],
                            peak_to_time=max(
                                [row["score"]["upper"]]
                                + [s["score"]["upper"] for s in rows if s["accepted"]]
                            ),
                            seconds=evolution,
                        )
                    ),
                    flush=True,
                )
            checking += perf_counter() - tick
        rows.append(row)
    accepted = [r for r in rows if r["accepted"]]
    stages = [s for r in rows for s in r["stages"] if not s.get("reused")]
    s = dict(
        tag=tag,
        sites=n,
        opening=h,
        horizon=horizon,
        seed=seed,
        scale_seed=scale or extrapolate,
        extrapolate=extrapolate,
        reached=accepted[-1]["t"],
        peak_upper=max(r["score"]["upper"] for r in accepted),
        peak_lower=max(r["score"]["lower"] for r in accepted),
        actual_opening_times=sorted(clocks),
        target=0.01,
        cap=cap,
        seconds=evolution,
        scoring_seconds=checking,
        forces=len(stages),
        converged=sum(z["converged"] for z in stages),
        matvecs=sum(z["matvecs"] for z in stages),
        solver_rtol=rtol,
        max_iter=iters,
        atol=atol,
    )
    dest = Path(__file__).parent / "results" / ("opening_" + tag + ".json.gz")
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(
            dict(summary=s, config=asdict(cfg), rows=rows),
            f,
            allow_nan=False,
            default=lambda v: v.item(),
        )
    tmp.replace(dest)
    print(json.dumps(s, default=lambda v: v.item()), flush=True)
    return s


def extend(source, tag, horizon, extra_seconds):
    """Resume a scored root at its true clock with a cold solver history."""
    from ..pump_scaling.resume import load_root

    out = Path(__file__).parent / "results"
    with gzip.open(out / ("opening_" + source + ".json.gz"), "rt") as f:
        old = json.load(f)
    summary = old["summary"]
    start = summary["reached"]
    saved_clock, x = load_root(out / f"opening_{source}_t{start:g}.npz")
    if start != saved_clock or horizon <= start:
        raise ValueError("continuation clock mismatch")
    options = dict(old["config"])
    options["solver"] = SolverConfig(**options["solver"])
    last = next(r for r in reversed(old["rows"]) if r["accepted"])
    cfg = replace(Config(**options), step=last["h"], seconds=extra_seconds)
    model = OpeningSeed(
        Pump(n=summary["sites"]),
        start,
        None,
        summary.get("scale_seed", False),
        summary.get("extrapolate", False),
    )
    rows = list(old["rows"])
    start_tick = perf_counter()
    checking = 0.0
    for t, x, row in evolve(
        model,
        horizon,
        cfg,
        initial=x,
        start_time=start,
        checkpoints=[t for t in (1.0, 2.0, 4.0, 8.0) if start < t <= horizon],
    ):
        if row["kind"] == "restart":
            continue
        row = dict(row, t=t, seconds=row["seconds"] + summary["seconds"])
        if row["accepted"]:
            tick = perf_counter()
            row["score"] = score(x, t, model.gamma, target=summary["target"])
            checking += perf_counter() - tick
        rows.append(row)
    elapsed = perf_counter() - start_tick - checking
    accepted = [r for r in rows if r["accepted"]]
    stages = [s for r in rows for s in r["stages"] if not s.get("reused")]
    end = accepted[-1]["t"]
    current = dict(
        summary,
        tag=tag,
        horizon=horizon,
        reached=end,
        peak_upper=max(r["score"]["upper"] for r in accepted),
        peak_lower=max(r["score"]["lower"] for r in accepted),
        seconds=summary["seconds"] + elapsed,
        scoring_seconds=summary["scoring_seconds"] + checking,
        forces=len(stages),
        converged=sum(z["converged"] for z in stages),
        matvecs=sum(z["matvecs"] for z in stages),
    )
    outfile = out / f"opening_{tag}.json.gz"
    tmp = outfile.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(
            dict(
                summary=current,
                config=old["config"],
                rows=rows,
                continuations=old.get("continuations", [])
                + [
                    dict(
                        source=source,
                        t=start,
                        cold_restart=True,
                        restart_config=asdict(cfg),
                    )
                ],
            ),
            f,
            allow_nan=False,
            default=lambda x: x.item(),
        )
    tmp.replace(outfile)
    np.savez_compressed(
        out / f"opening_{tag}_t{end:g}.npz",
        t=end,
        n=x.n,
        **{f"core{j}": a for j, a in enumerate(x.tensors)},
    )
    print(json.dumps(current, default=lambda x: x.item()), flush=True)
    return current


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--h", type=float, default=0.02)
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--cap", type=int, default=16)
    p.add_argument("--iters", type=int, default=96)
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--atol", type=float, default=0.0002)
    p.add_argument("--seconds", type=float, default=180.0)
    p.add_argument("--cold", action="store_true")
    p.add_argument("--scale", action="store_true")
    p.add_argument("--extrapolate", action="store_true")
    p.add_argument("--resume", help="source tag with a saved scored endpoint")
    a = p.parse_args()
    if a.resume:
        extend(a.resume, a.tag, a.T, a.seconds)
    else:
        run(
            a.tag,
            a.n,
            a.h,
            a.T,
            a.cap,
            a.iters,
            a.rtol,
            a.atol,
            a.seconds,
            not a.cold,
            a.scale,
            a.extrapolate,
        )
