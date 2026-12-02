"""Run and independently score physical-site pump TDVP trajectories."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import resource
import signal
from time import perf_counter

import numpy as np
from .pump_spatial import run

OUT = Path(__file__).parent / "results" / "pump"


@dataclass(frozen=True)
class Case:
    n: int
    cap: int
    correction: int
    ds: float = 0.09
    stop: float = 16.0
    opening: float = 0.001
    budget: float = 160.0
    exact: bool = False
    trust: float = None
    max_dt: float = None
    fast: bool = False
    dark: bool = False

    @property
    def name(self):
        return (
            f"n{self.n}_chi{self.cap}_k{self.correction}_ds{self.ds:g}_open{self.opening:g}_t{self.stop:g}"
            + ("_exact" if self.exact else "")
            + (f"_trust{self.trust:g}" if self.trust is not None else "")
            + ("_dark" if self.dark else "")
            + ("_stream" if self.fast else "")
            + (f"_dt{self.max_dt:g}" if self.max_dt else "")
        )


def evaluate(c):
    from .observers import score

    times = [
        t
        for t in (
            0.002,
            0.005,
            0.01,
            0.025,
            0.05,
            0.1,
            0.25,
            0.5,
            1.0,
            2.0,
            4.0,
            8.0,
            16.0,
            32.0,
            64.0,
            128.0,
        )
        if t <= c.stop and t >= c.opening
    ] + [c.stop]
    OUT.mkdir(parents=True, exist_ok=True)
    samples = []
    events = []
    started = perf_counter()

    def timeout(*_):
        raise TimeoutError("evolution_wall_budget")

    old = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, c.budget)
    failure = ""
    try:
        for t, x, receipt in run(
            c.n,
            c.cap,
            times,
            c.opening,
            c.ds,
            c.correction,
            exact=c.exact,
            trust=c.trust,
            max_dt=c.max_dt,
            fast=c.fast,
            dark_retract=c.dark,
        ):
            stages = receipt.pop("stages", [])
            r0 = [
                s["projected_residual_before"]
                for s in stages
                if s["projected_residual_before"] is not None
            ]
            r1 = [
                s["projected_residual_after"]
                for s in stages
                if s["projected_residual_after"] is not None
            ]
            r2 = [
                s["projected_residual_with_cut_and_radial_upper"]
                for s in stages
                if s.get("projected_residual_with_cut_and_radial_upper") is not None
            ]
            samples.append(x)
            events.append(
                dict(
                    t=t,
                    **receipt,
                    max_stage_relative_before=max(r0, default=None),
                    max_stage_relative_after=max(r1, default=None),
                    max_stage_effective_upper=max(r2, default=None),
                    bond=x.bond_dimension(),
                    elapsed=perf_counter() - started,
                )
            )
    except (TimeoutError, np.linalg.LinAlgError, ValueError, ArithmeticError) as exc:
        failure = str(exc)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    evolution = perf_counter() - started
    for v, x in zip(events, samples):
        v.update(score("pump", v["t"], x, pump_cap=96))
        if not np.isfinite(v["signed_upper"]):
            raise ValueError("non-finite signed score")
    payload = dict(
        case=asdict(c),
        failure=failure,
        reached=events[-1]["t"],
        events=events,
        evolution_seconds=evolution,
        scoring_seconds=perf_counter() - started - evolution,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    path = OUT / (c.name + ".json")
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    if c.exact or c.name in (
        "n6_chi16_k4_ds0.09_open0.001_t16",
        "n12_chi24_k0_ds0.09_open0.001_t16",
        "n8_chi16_k4_ds0.09_open0.001_t16",
    ):
        chosen = [
            i
            for i, v in enumerate(events)
            if v["t"] in (0.0, c.opening, 0.1, 1.0, c.stop)
        ]
        arrays = {
            f"x{j}_{site}": a
            for j in chosen
            for site, a in enumerate(samples[j].tensors)
        }
        np.savez_compressed(
            OUT / (c.name + ".npz"),
            **arrays,
            times=[events[j]["t"] for j in chosen],
            indices=chosen,
        )
    print(
        c.name,
        events[-1]["t"],
        events[-1]["signed_upper"],
        evolution,
        failure,
        flush=True,
    )
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("n", type=int)
    p.add_argument("cap", type=int)
    p.add_argument("iterations", type=int)
    p.add_argument("--ds", type=float, default=0.09)
    p.add_argument("--stop", type=float, default=16)
    p.add_argument("--opening", type=float, default=0.001)
    p.add_argument("--budget", type=float, default=160)
    p.add_argument(
        "--exact", action="store_true", help="contract physical Sylvester RHS directly"
    )
    p.add_argument("--trust", type=float)
    p.add_argument("--max-dt", type=float)
    p.add_argument("--stream", action="store_true")
    p.add_argument("--dark-retract", action="store_true")
    args = p.parse_args()
    evaluate(
        Case(
            args.n,
            args.cap,
            args.iterations,
            args.ds,
            args.stop,
            args.opening,
            args.budget,
            args.exact,
            args.trust,
            args.max_dt,
            args.stream,
            args.dark_retract,
        )
    )
