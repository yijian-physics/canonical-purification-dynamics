"""Physical-site TDVP continuation from a normalized moment polynomial for S120."""

import argparse
from dataclasses import asdict
from functools import partial
import gzip
import json
from pathlib import Path
import resource
import signal
from time import perf_counter

import numpy as np

from . import tdvp
from .bridge_block import block_gap
from .moment_root import choose
from .replica import SpinClocks
from .tdvp_run import score

OUT = Path(__file__).parent / "results" / "bridge"


def regauge(x):
    """Canonicalize without discarding positive singular values or reducing the cap."""
    out, info = tdvp.tn.compress(x, x.bond_dimension(), tolerance=0.0)
    if info["discarded_bound"] != 0:
        raise ArithmeticError("certificate_regauging_discard")
    return out


def increment_lower(x):
    """Lower bound on the least eigenvalue of sqrt(d) x after a gauge change."""
    x = regauge(x)
    return max(tdvp.pauli_gap(x, b) for b in (2, 3))


def opening(n, t, chi, work, degree, polynomial, pauli, *, blocks=True, replicas=1):
    rho = tdvp.channel(tdvp.initial(n), t)
    trial, _ = choose(SpinClocks(n, t), target=1e-12, max_nodes=replicas)
    if trial.degree not in (1, 3):
        raise ArithmeticError("moment_proposal_unavailable")
    proposed = tdvp.tn.MPS(n, max_bond=trial.formal_bond)
    proposed.tensors = trial.cores("x")
    x = tdvp.hermitian_round(proposed, chi, normalize=True)
    # The finite channel applied to the numerical product opening is positive.
    # For any beta >= 0, lower(X - beta * sqrt(d)rho) also lower-bounds X.
    anchor = tdvp.channel(tdvp.initial(n), t)
    anchor.tensors = [np.sqrt(2.0) * a for a in anchor.tensors]
    # Per-site floating multiplication is covered by the same numerical
    # arithmetic convention as the original TDVP Pauli and defect ledgers.
    coefficient = float(trial.coeff[1]) / np.sqrt(float(sum(trial.norm2) / 2))
    candidates = [tdvp.pauli_gap(x)]
    candidates.extend(
        increment_lower(tdvp.tn.add(x, anchor, beta=-beta))
        for beta in (max(0.0, coefficient), 0.5, 0.375, 0.25)
    )
    if blocks:
        candidates.extend(block_gap(x, b) for b in (3, 5, 6))
    return x, dict(
        lower=max(candidates),
        opening_lower_candidates=candidates,
        uncompressed_moment_signed_upper=float(trial.bound),
        source_degree=trial.degree,
        seed_scaled_density=tdvp.scaled_length(n)
        * tdvp.tn.distance(tdvp.multiply(x, x), rho),
    )


def step_lower(trial, previous, h, previous_lower, c, *, blocks=True):
    """Use unitality and an actual endpoint difference to transport a sign bound."""
    gap = tdvp.pauli_gap(trial)
    if gap > 0.05:
        return gap
    if blocks:
        for width in (3, 5, 6):
            gap = block_gap(trial, width)
            if gap > 0.05:
                return gap
    residual = tdvp.tn.add(trial, tdvp.channel(previous, h), beta=-1.0)
    transported = previous_lower + increment_lower(residual)
    if transported > 0:
        return transported
    return max(transported, tdvp.sign(trial, c.work, pauli=c.pauli))


def run(n, t, cap, h, stop, seconds=120, blocks=True, replicas=1):
    case = tdvp.Run(
        n=n, start=t, chi=cap, work=max(8, 2 * cap), h=h, stop=stop, budget=seconds
    )
    rows, checkpoints = [], []

    def observe(t, x):
        if any(abs(t - k) < 1e-10 for k in (case.start, 2, 4, 8, 16, 32, stop)):
            checkpoints.append((t, x))

    def timeout(*args):
        raise TimeoutError("wall_budget")

    prev = signal.signal(signal.SIGALRM, timeout)
    start = perf_counter()
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        tdvp.drive(
            case,
            rows.append,
            observe,
            opening_fn=partial(opening, blocks=blocks, replicas=replicas),
            step_sign=partial(step_lower, blocks=blocks),
        )
    except (TimeoutError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        last = max(
            (r["t"] for r in rows if r["kind"] in ("accepted", "opening")), default=0.0
        )
        rows.append(dict(kind="failed", t=last, reason=str(exc)))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)
    runtime = perf_counter() - start
    scores = [dict(t=t, **score(case.n, t, x)) for t, x in checkpoints]
    payload = dict(
        case=asdict(case),
        opening_method="normalized moment polynomial with Hermitian TT rounding",
        allowed_interpolation_nodes=replicas,
        sign_method="local operator blocks" if blocks else "transport",
        rows=rows,
        scores=scores,
        evolution_seconds=runtime,
        scoring_seconds=perf_counter() - start - runtime,
        peak_worker_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    OUT.mkdir(exist_ok=True)
    suffix = "_block" if blocks else ""
    if replicas > 1:
        suffix += f"_nodes{replicas}"
    path = OUT / f"n{n}_start{t:g}_stop{stop:g}_chi{cap}_h{h:g}{suffix}.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump(payload, f, allow_nan=False)
    accepted = [r for r in rows if r["kind"] in ("opening", "accepted")]
    print(
        path.name,
        rows[-1],
        max((r["cp_bound"] for r in accepted), default=None),
        runtime,
        flush=True,
    )
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("n", type=int)
    p.add_argument("t", type=float)
    p.add_argument("chi", type=int)
    p.add_argument("h", type=float)
    p.add_argument("--stop", type=float, default=32.0)
    p.add_argument("--seconds", type=float, default=120.0)
    p.add_argument("--transport-only", action="store_true")
    p.add_argument("--nodes", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    run(
        args.n,
        args.t,
        args.chi,
        args.h,
        args.stop,
        args.seconds,
        not args.transport_only,
        args.nodes,
    )
