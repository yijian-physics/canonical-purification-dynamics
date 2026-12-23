"""Sequential local-unitary lifts of the S120 dephasing channels."""

import argparse
from copy import deepcopy
from functools import lru_cache
import gzip
import json
from pathlib import Path
import resource
import sys
from time import perf_counter, process_time

import numpy as np

from factor_tdvp.tangent_solver import matrix
from ..coherent_long_time.tdvp import initial
from ..offcritical_siip.spin_score import dense_blocks
from .core import geometry, update

OUT = Path(__file__).parent / "results"
BENCH = Path(__file__).parents[1] / "compact_siip" / "results"
MARKS = [0.0, 0.01, 0.02, 0.05, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def terms(n, gamma):
    """(first site, support, rate) in the common jump eigenbasis."""
    if n < 2 or gamma < 0 or not np.isfinite(gamma):
        raise ValueError("expected n >= 2 and a finite nonnegative onsite rate")
    # Independent jumps proportional to the same endpoint operator add in rate.
    onsite = [(j, 1, gamma + int(j in (0, n - 1))) for j in range(n)]
    return [(j, 2, 1.0) for j in range(n - 1)] + [v for v in onsite if v[2]]


@lru_cache(maxsize=128)
def squared_difference(width, start, count):
    """Squared bit-count gap contributed by the part of a jump inside a window."""
    states = np.arange(1 << width)
    label = np.zeros_like(states)
    for j in range(start, start + count):
        label += (states >> (width - j - 1)) & 1
    delta = label[:, None] - label[None, :]
    return delta * delta


def channel(h, term, width):
    site, support, rate = term

    def act(rho, fit_start):
        gaps = squared_difference(width, site - fit_start, support)
        return rho * np.exp((-2.0 * h * rate) * gaps)

    return act


def scheduled_marginal(start, width, jumps, elapsed):
    """Exact local marginal from elapsed commuting jumps and the physical vacuum.

    Partial tracing identifies the exterior bra and ket bits. Every crossing
    jump contributes its interior bit-count gap, independently of exterior bits.
    """
    exponent = np.zeros((1 << width, 1 << width))
    for (site, span, rate), time in zip(jumps, elapsed):
        left, right = max(start, site), min(start + width, site + span)
        if left < right and time:
            exponent += (rate * time) * squared_difference(
                width, left - start, right - left
            )
    return np.exp(-2.0 * exponent) / (1 << width)


def step(state, jumps, elapsed, h, active, fit, cap, marginals, symmetric):
    work = []
    order = list(range(len(jumps)))
    if symmetric:
        h *= 0.5
        order += order[::-1]
    for idx in order:
        term = jumps[idx]
        site, support, _ = term
        _, _, left, width = geometry(state.n, site, support, active, fit)
        rho = (
            scheduled_marginal(left, width, jumps, elapsed)
            if marginals == "scheduled"
            else None
        )
        info = update(
            state, site, support, channel(h, term, width), active, fit, cap, before=rho
        )
        work.append(info)
        elapsed[idx] += h
    return work


def clocks(n, gamma, horizon, subdivisions, max_step, mesh="matched"):
    path = BENCH / f"opening_budget_n{n}_g{gamma:g}_extra2.json.gz"
    if mesh not in ("matched", "fixed"):
        raise ValueError("unknown physical time mesh")
    if mesh == "matched" and path.exists():
        with gzip.open(path, "rt") as f:
            base = [r["t"] for r in json.load(f)["rows"] if r["accepted"]]
        source = path.name
    else:
        base = MARKS
        source = "fixed transient and late times"
    base = np.array([x for x in base if x < horizon] + [horizon])
    times = [0.0]
    for x, y in zip(base, base[1:]):
        count = max(subdivisions, int(np.ceil((y - x) / max_step)))
        times.extend(np.linspace(x, y, count + 1)[1:].tolist())
    return times, source


def peak_rss():
    size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return size / (2**20 if sys.platform == "darwin" else 1024)


def run(
    n,
    gamma,
    active,
    fit,
    cap,
    marginals="incoming",
    subdivisions=1,
    max_step=8.0,
    horizon=8.0,
    symmetric=False,
    order="bonds-first",
    cost_only=False,
    mesh="matched",
):
    if (
        not 2 <= active <= fit <= n
        or cap < 1
        or subdivisions < 1
        or not np.isfinite(horizon)
        or not np.isfinite(max_step)
        or horizon <= 0
        or max_step <= 0
    ):
        raise ValueError("invalid lift geometry, cap or time mesh")
    if marginals not in ("incoming", "scheduled"):
        raise ValueError("unknown source of local physical marginals")
    times, source = clocks(n, gamma, horizon, subdivisions, max_step, mesh)
    wall, cpu = perf_counter(), process_time()
    x = initial(n)
    x.max_bond = cap
    jumps = terms(n, gamma)
    if order == "spatial":
        jumps.sort(key=lambda term: (term[0], term[1]))
    elif order == "sites-first":
        jumps.sort(key=lambda term: (term[1], term[0]))
    elif order == "layers":
        jumps.sort(key=lambda term: (term[1], term[0] % 2, term[0]))
    elif order != "bonds-first":
        raise ValueError("unknown physical term schedule")
    elapsed = np.zeros(len(jumps))
    saved = [] if cost_only else [deepcopy(x)]
    points = [dict(t=0.0, gates=0, bond=1, max_fit_residual=0.0, discarded=0.0)]
    for t, end in zip(times, times[1:]):
        work = step(x, jumps, elapsed, end - t, active, fit, cap, marginals, symmetric)
        points.append(
            dict(
                t=end,
                gates=len(work),
                bond=x.bond_dimension(),
                max_fit_residual=max(r["fit_residual"] for r in work),
                discarded=sum(r["discarded"] for r in work),
            )
        )
        if not cost_only:
            saved.append(deepcopy(x))
    evolve_s = perf_counter() - wall
    cpu_s = process_time() - cpu
    evolve_rss = peak_rss()
    wall = perf_counter()
    for row, y in zip(points, saved):
        t = row["t"]
        row["signed_error"] = (
            float(np.linalg.norm(matrix(y) - dense_blocks(n, t, gamma))) if t else 0.0
        )
    scoring_s = perf_counter() - wall
    worst = None if cost_only else max(points, key=lambda r: r["signed_error"])
    summary = dict(
        model="spin",
        n=n,
        gamma=gamma,
        active=active,
        fit=fit,
        cap=cap,
        marginals=marginals,
        symmetric=symmetric,
        order=order,
        subdivisions=subdivisions,
        max_step=max_step,
        horizon=horizon,
        reached=times[-1],
        mesh_source=source,
        mesh=mesh,
        steps=len(points) - 1,
        gates=sum(p["gates"] for p in points),
        peak=None if cost_only else worst["signed_error"],
        worst_t=None if cost_only else worst["t"],
        terminal=None if cost_only else points[-1]["signed_error"],
        peak_bond=max(p["bond"] for p in points),
        passed=None if cost_only else worst["signed_error"] <= 0.01,
        evolution_s=evolve_s,
        cpu_s=cpu_s,
        observer_s=scoring_s,
        evolution_rss_mib=evolve_rss,
        combined_rss_mib=peak_rss(),
    )
    return dict(summary=summary, points=points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("gamma", type=float)
    parser.add_argument("active", type=int)
    parser.add_argument("fit", type=int)
    parser.add_argument("cap", type=int)
    parser.add_argument(
        "--marginals", choices=["incoming", "scheduled"], default="incoming"
    )
    parser.add_argument("--subdivisions", type=int, default=1)
    parser.add_argument("--max-step", type=float, default=8.0)
    parser.add_argument("--horizon", type=float, default=8.0)
    parser.add_argument("--symmetric", action="store_true")
    parser.add_argument(
        "--order",
        choices=("bonds-first", "spatial", "sites-first", "layers"),
        default="bonds-first",
    )
    parser.add_argument(
        "--cost-only",
        action="store_true",
        help="Time just evolution in a clean process; print without saving a scored journal.",
    )
    parser.add_argument(
        "--mesh",
        choices=("matched", "fixed"),
        default="matched",
        help="Use optimized accepted times when available or a prespecified physical grid",
    )
    args = parser.parse_args()
    result = run(**vars(args))
    tag = (
        f"spin_n{args.n}_g{args.gamma:g}_w{args.active}_r{args.fit}_c{args.cap}_{args.marginals}"
        f"_s{args.subdivisions}_h{args.max_step:g}_t{args.horizon:g}"
        + ("_sym" if args.symmetric else "")
        + (f"_{args.order}" if args.order != "bonds-first" else "")
        + ("_fixed" if args.mesh == "fixed" else "")
    )
    if not args.cost_only:
        OUT.mkdir(exist_ok=True)
        with gzip.open(OUT / (tag + ".json.gz"), "wt") as f:
            json.dump(result, f, allow_nan=False)
    print(json.dumps(result["summary"]), flush=True)


if __name__ == "__main__":
    main()
