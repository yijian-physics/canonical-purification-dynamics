"""Run and score matched native ring trials; independent scores follow evolution."""

import argparse
from dataclasses import dataclass, asdict
from fractions import Fraction
import gzip
import json
import resource
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from ..root_only_certified import ring_tt as tt
from ..root_only_certified.ring_native import pack
from ..root_only_certified.ring_observer import vector
from ..root_only_certified import rational_ring as rational
from ..spcg_galerkin_scaling.ring_reference import references
from ..adaptive_stabilized.scan_tdvp import parity_round
from .ring_force import force

OUT = Path(__file__).parent / "results" / "ring"
GRID = (1e-5, 0.001, 1 / 256, 0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


@dataclass(frozen=True)
class Case:
    n: int = 6
    alpha: float = 0.44
    cap: int = 8
    arm: str = "A"
    T: float = 8.0
    h: float = 0.3
    work: int = 16
    metric: str = "product"
    scheme: str = "rk4"
    warm: bool = True
    rtol: float = 2e-6
    iterations: int = 60
    budget: float = 65
    initial_cap: int = 0
    adapt_tol: float = 1e-5
    strict: float = 0.0
    refined: bool = False
    repeat: int = 0
    group: str = "train"

    @property
    def name(self):
        return f"{self.group}_{self.n}_{self.alpha:g}_{self.cap}_{self.arm}_{self.T:g}_{self.h:g}_{self.work}_{self.metric}_{self.scheme}_{int(self.warm)}_{self.initial_cap}_{self.strict:g}_{self.repeat}"


class LocalCheck:
    """A posteriori Hellinger telescope on each stored endpoint with exact rational enclosures."""

    def __init__(self, c, x):
        self.cols, self.den = rational.generator(c.n, Fraction(str(c.alpha)))
        values, den = rational.amplitudes(x)
        self.upper = rational.distance(values, den, [1] * len(values), len(values))

    def propose(self, x, y, t, end):
        v, d = rational.amplitudes(x)
        w, e = rational.amplitudes(y)
        q, u, tail, _ = rational.taylor(
            self.cols, self.den, v, d, Fraction(end) - Fraction(t)
        )
        clip = Fraction(sum(-min(z, 0) for z in q), u)
        increment = rational.distance(w, e, q, u) + rational.sqrt_bounds(tail + clip)[1]
        total = self.upper + increment
        sign = (
            2 * rational.sqrt_bounds(Fraction(sum(min(a, 0) ** 2 for a in w), e * e))[1]
        )
        return total, rational.up_decimal(total + sign)


def one_step(x, warm, h, cap, c, deadline):
    records = []
    cuts = []
    stages = []

    def velocity(y, prior):
        try:
            if perf_counter() > deadline:
                raise TimeoutError("wall_budget")
            out, seed, r = force(
                y,
                c.alpha,
                c.arm,
                c.work,
                c.metric,
                c.rtol,
                c.iterations,
                prior if c.warm else None,
                refined=c.refined,
            )
        except (TimeoutError, ArithmeticError, np.linalg.LinAlgError) as exc:
            exc.stages = list(records)
            raise
        records.append(r)
        return out, seed

    def retract(y):
        state, cut = tt.rounded(y, cap, normalize=True)
        cuts.append(cut)
        return state

    k, seed = velocity(x, warm)
    stages.append(k)
    mid = retract(tt.add(x, k, h / 2))
    k, seed = velocity(mid, seed)
    stages.append(k)
    if c.scheme == "midpoint":
        out = retract(tt.add(x, k, h))
    elif c.scheme == "rk4":
        mid = retract(tt.add(x, k, h / 2))
        k, seed = velocity(mid, seed)
        stages.append(k)
        end = retract(tt.add(x, k, h))
        k, seed = velocity(end, seed)
        stages.append(k)
        y = x
        for k, coef in zip(stages, (1, 2, 2, 1)):
            y = tt.add(y, k, h * coef / 6)
        out = retract(y)
    else:
        raise ValueError(c.scheme)
    return out, seed, records, max(cuts)


def run(c):
    OUT.mkdir(exist_ok=True, parents=True)
    journal = OUT / (c.name + ".json.gz")
    if journal.exists():
        return
    clock = perf_counter()
    tt.FAST_REDUCE.set(True)
    x = tt.uniform(c.n)
    t = 0.0
    cap = c.initial_cap or c.cap
    warm = None
    saved = [x]
    times = [0.0]
    records = []
    rej = 0
    status = "complete"
    checker = LocalCheck(c, x) if c.strict else None
    strict_h = c.h
    for end in sorted({c.T, *[v for v in GRID if v < c.T]}):
        while t < end - 1e-13:
            h = min(strict_h, end - t)
            tick = perf_counter()
            try:
                y, seed, stages, loss = one_step(x, warm, h, cap, c, clock + c.budget)
            except (TimeoutError, ArithmeticError, np.linalg.LinAlgError) as exc:
                status = str(exc)
                records.append(
                    dict(
                        t=t,
                        h=h,
                        accepted=False,
                        reason=status,
                        stages=getattr(exc, "stages", []),
                        seconds=perf_counter() - tick,
                    )
                )
                break
            r = dict(
                t=t,
                h=h,
                cap=cap,
                stages=stages,
                loss=loss,
                seconds=perf_counter() - tick,
            )
            if c.initial_cap and loss > max(1e-13, c.adapt_tol * h) and cap < c.cap:
                cap = min(c.cap, 2 * cap)
                records.append(dict(**r, accepted=False, reason="grow_state_bond"))
                rej += 1
                continue
            lo, _hi, _ = tt.positivity(y, visits=256)
            if lo <= 0 and c.refined:
                lo, _hi, _ = tt.positivity(y, visits=2048)
            if lo <= 0:
                records.append(
                    dict(**r, accepted=False, reason="stored_sign_unresolved")
                )
                status = "stored_sign_unresolved"
                break
            new = end if end - t <= strict_h else t + h
            if checker:
                start_cert = perf_counter()
                total, upper = checker.propose(x, y, t, new)
                r.update(cert_upper=upper, cert_seconds=perf_counter() - start_cert)
                if Fraction(upper) > Fraction(str(c.strict)) * Fraction(new) / Fraction(
                    c.T
                ):
                    records.append(
                        dict(**r, accepted=False, reason="certificate_budget")
                    )
                    rej += 1
                    strict_h = h / 2
                    if strict_h < 1e-9 or rej >= 30:
                        status = "certificate_budget"
                        break
                    continue
                checker.upper = total
                strict_h = min(c.h, 1.5 * h)
            r.update(t=new, accepted=True, lower=lo, root_bond=y.bond)
            records.append(r)
            x = y
            t = new
            warm = seed
            saved.append(x)
            times.append(t)
            if c.initial_cap and cap > c.initial_cap and len(times) % 5 == 0:
                # Test a cheaper cap on the actual stored root; only switch the
                # *next* step budget. The present state and ledger stay intact.
                smaller = max(c.initial_cap, cap // 2)
                _, err = tt.rounded(x, smaller)
                if err < 0.05 * c.adapt_tol * h:
                    cap = smaller
        if status != "complete":
            break
    elapsed = perf_counter() - clock
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1048576 if sys.platform == "darwin" else 1024
    )
    try:
        if c.n > 16:
            # No global observer above this cap. Report the known exact initial
            # root and the norm-based interval for other accepted states.
            scores = [
                dict(t=v, lower=0.0, upper=(0.0 if not v else 2.0000000001))
                for v in times
            ]
        else:
            scores = []
            for u, state, p in zip(
                times, saved, references(c.n, c.alpha, "uniform", times)
            ):
                actual = vector(state)
                exact = np.sqrt(np.maximum(p, 0.0))
                e = float(np.linalg.norm(actual - exact))
                row = dict(
                    t=u,
                    lower=e,
                    upper=e,
                    density_l1=float(np.linalg.norm(actual**2 - p, 1)),
                    negative=float(np.linalg.norm(np.minimum(actual, 0))),
                    norm=float(np.linalg.norm(actual)),
                )
                if u in GRID or u == times[-1]:
                    floor = max(
                        (
                            np.linalg.norm(
                                np.linalg.svd(
                                    exact.reshape(2**j, -1), compute_uv=False
                                )[state.bond :]
                            )
                            for j in range(1, c.n // 2 + 1)
                        ),
                        default=0.0,
                    )
                    rounded, _, _ = parity_round(exact, c.n, state.bond)
                    row.update(
                        rank_floor=float(floor),
                        achievable=float(np.linalg.norm(exact - rounded)),
                    )
                scores.append(row)
    except (MemoryError, ValueError) as exc:
        raise ValueError(f"Independent observer failed for {c.name}") from exc
    arrays = {}
    # All steps are retained on the small chains; larger archives retain requested observations and terminal state.
    ids = [
        j
        for j, u in enumerate(times)
        if c.n <= 8 or u in GRID or j in (0, len(times) - 1)
    ]
    for j in ids:
        arrays[f"x{j}"], arrays[f"q{j}"] = pack(saved[j])
    np.savez_compressed(
        OUT / (c.name + ".npz"), times=np.array(times)[ids], indices=ids, **arrays
    )
    payload = dict(
        case=asdict(c),
        records=records,
        status=status,
        scored=scores,
        reached=t,
        elapsed=elapsed,
        rss_mib=rss,
        scoring_seconds=perf_counter() - clock - elapsed,
    )
    with gzip.open(journal, "wt") as f:
        json.dump(payload, f, allow_nan=False, separators=(",", ":"))
    print(
        c.name,
        status,
        round(t, 5),
        round(max(s["upper"] for s in scores), 7),
        round(elapsed, 2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=json.loads)
    run(Case(**p.parse_args().case))
