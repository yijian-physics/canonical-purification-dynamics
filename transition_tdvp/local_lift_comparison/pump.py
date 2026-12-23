"""Local-unitary Procrustes lifts of spatial creation jumps in the Fock basis."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import resource
import sys
from time import perf_counter, process_time

import numpy as np

from factor_tdvp.tangent_solver import matrix, tn
from ..offcritical_siip.pump_study import dense_root
from ..pump_scaling.representation import score
from . import core


CREATE = np.array([[0.0, 0.0], [1.0, 0.0]])
Z = np.diag([1.0, -1.0])
MARKS = (0.0001, 0.001, 0.01, 0.03, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0)
OUT = Path(__file__).parent / "results"


@dataclass(frozen=True)
class Jump:
    start: int
    width: int
    rate: float


def schedule(n, gamma, order="bonds-first"):
    """Choose the first gain layer and reverse the entire sweep symmetrically."""
    if n < 2 or gamma < 0 or not np.isfinite(gamma):
        raise ValueError("invalid chain size or uniform onsite gain")
    bonds = [Jump(j, 2, 2.0) for j in range(n - 1)]
    sites = [Jump(j, 1, gamma) for j in range(n)] if gamma else []
    if order == "bonds-first":
        events = bonds + sites
    elif order == "sites-first":
        events = sites + bonds
    else:
        raise ValueError("unknown physical term schedule")
    return tuple(
        [(j, 0.5) for j in events[:-1]]
        + [(events[-1], 1.0)]
        + [(j, 0.5) for j in reversed(events[:-1])]
    )


@lru_cache(maxsize=512)
def kraus(width, rate, h):
    """The no-jump and creation Kraus operators, inside the physical term."""
    if width not in (1, 2) or not np.isfinite([rate, h]).all() or min(rate, h) < 0:
        raise ValueError("expected a finite onsite or nearest-neighbor gain")
    j = (
        CREATE
        if width == 1
        else (np.kron(CREATE, np.eye(2)) + np.kron(Z, CREATE)) / np.sqrt(2)
    )
    return (
        np.eye(2**width) + np.expm1(-rate * h / 2) * (j.T @ j),
        np.sqrt(-np.expm1(-rate * h)) * j,
    )


@lru_cache(maxsize=64)
def prefix_sign(width):
    signs = np.ones(1)
    for _ in range(width):
        signs = np.kron(signs, [1.0, -1.0])
    return signs


def apply_channel(physical, fit_start, jump, h):
    """Physical channel on a contiguous fitting marginal with its JW prefix."""
    skip = jump.start - fit_start
    length = (len(physical) - 1).bit_length()
    right = length - skip - jump.width
    if min(skip, right) < 0 or physical.shape != (2**length, 2**length):
        raise ValueError("jump must fit within a square physical marginal")
    shape = (2**skip, 2**jump.width, 2**right) * 2
    rho = physical.reshape(shape)
    no_jump, gain = kraus(jump.width, jump.rate, h)

    def conjugate(op):
        return np.einsum("ab,lbrmds,cd->larmcs", op, rho, op.conj(), optimize=True)

    parity = prefix_sign(skip)
    made = conjugate(gain)
    made *= parity[:, None, None, None, None, None]
    made *= parity[None, None, None, :, None, None]
    return (conjugate(no_jump) + made).reshape(physical.shape)


@lru_cache(maxsize=16)
def sectors(width):
    blocks = []
    for particles in range(1, width + 1):
        subset = np.array(list(combinations(range(width), particles)), int)
        ids = np.sum(1 << (width - 1 - subset), axis=1)
        blocks.append((subset, ids))
    return blocks


def gaussian_density(holes):
    """Fock density from a number-conserving local hole covariance."""
    q, u = np.linalg.eigh((holes + holes.T) * 0.5)
    if np.min(q) < -1e-10 or np.max(q) > 1 + 1e-10:
        raise ArithmeticError("nonphysical local gain cache")
    q = np.clip(q, 0, 1)
    diagonal = np.ones(1)
    for a in q:
        diagonal = np.kron(diagonal, [a, 1 - a])
    rho = np.diag(diagonal)
    for subset, ids in sectors(len(q)):
        minor = u[subset[:, None, :, None], subset[None, :, None, :]]
        frame = np.linalg.det(minor)
        rho[np.ix_(ids, ids)] = (frame * diagonal[ids]) @ frame.T
    return rho


class WindowCaches:
    """Independent open-window gain evolutions. Each cache has fixed buffer."""

    def __init__(self, n, schedule, active, fit, buffer):
        self.regions = {}
        self.affected = {}
        for jump, _ in schedule:
            _, _, start, width = core.geometry(n, jump.start, jump.width, active, fit)
            key = (start, width)
            if key not in self.regions:
                lo, end = max(0, start - buffer), min(n, start + width + buffer)
                self.regions[key] = lo, np.eye(end - lo)
        # Invert the containment map locally. A full scan of all the windows
        # for each jump would take quadratic time at fixed cache width.
        by_start = {}
        for jump, _ in schedule:
            if jump not in self.affected:
                self.affected[jump] = []
                by_start.setdefault(jump.start, []).append(jump)
        for lo, holes in self.regions.values():
            for start in range(lo, lo + len(holes)):
                for jump in by_start.get(start, ()):
                    if start + jump.width <= lo + len(holes):
                        self.affected[jump].append((start - lo, holes))

    def density(self, start, width):
        lo, holes = self.regions[start, width]
        selection = slice(start - lo, start - lo + width)
        return gaussian_density(holes[selection, selection])

    def advance(self, jump, h):
        a = np.expm1(-jump.rate * h / 2) / jump.width
        for start, holes in self.affected[jump]:
            selection = slice(start, start + jump.width)
            # Q' = exp(-h |l><l|/2) Q exp(-h |l><l|/2).
            holes[selection, :] += a * holes[selection, :].sum(axis=0)
            holes[:, selection] += a * holes[:, selection].sum(axis=1)[:, None]


def clocks(horizon, dt, extras=()):
    if min(horizon, dt) <= 0 or not np.isfinite([horizon, dt]).all():
        raise ValueError("positive finite times required")
    t = 0.0
    for mark in sorted({horizon, *(v for v in (*MARKS, *extras) if 0 < v < horizon)}):
        count = int(np.ceil((mark - t) / dt - 1e-12))
        for target in np.linspace(t, mark, max(1, count) + 1)[1:]:
            yield float(target)
        t = mark


def memory_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def run(
    n,
    gamma,
    active,
    fit,
    cap,
    dt,
    horizon=8.0,
    provider="root",
    buffer=1,
    stop_on_miss=False,
    diagnose=False,
    timing_only=False,
    order="bonds-first",
):
    tick = perf_counter()
    jumps = schedule(n, gamma, order)
    if (
        not 2 <= active <= fit <= n
        or cap < 1
        or provider not in ("root", "cache")
        or buffer < 0
    ):
        raise ValueError("invalid local pump lift controls")
    x = tn.vacuum(n)
    cache = WindowCaches(n, jumps, active, fit, buffer) if provider == "cache" else None
    setup = perf_counter() - tick
    evolution = cpu = observer = truncation = maxfit = 0.0
    gates = 0
    peak_bond = 1
    rows = [
        dict(t=0.0, lower=0.0, upper=0.0, bond=1, gates=0, max_fit=0.0, discarded=0.0)
    ]
    previous = 0.0
    for steps, t in enumerate(clocks(horizon, dt), 1):
        h = t - previous
        start = perf_counter()
        start_cpu = process_time()
        step_cut = step_fit = 0.0
        for jump, frac in jumps:

            def channel(rho, left):
                return apply_channel(rho, left, jump, frac * h)

            if cache is None:
                r = core.update(x, jump.start, jump.width, channel, active, fit, cap)
                residual, cut = r["fit_residual"], r["discarded"]
            else:
                a, w, left, width = core.geometry(
                    n, jump.start, jump.width, active, fit
                )
                before = cache.density(left, width)
                gate = core.fit(before, channel(before, left), a - left, w)
                cut = core.apply(x, a, w, gate, cap)
                residual = gate.residual
                cache.advance(jump, frac * h)
            step_cut += cut
            step_fit = max(step_fit, residual)
            peak_bond = max(peak_bond, x.bond_dimension())
        cpu += process_time() - start_cpu
        evolution += perf_counter() - start
        gates += len(jumps)
        maxfit = max(maxfit, step_fit)
        truncation += step_cut
        previous = t
        if timing_only:
            continue
        start = perf_counter()
        diagnostic = {}
        if n <= 8:
            target = dense_root(n, t, gamma)
            actual = matrix(x)
            if diagnose:
                u, s, _ = np.linalg.svd(actual, full_matrices=False)
                positive = (u * s) @ u.conj().T
                diagnostic = dict(
                    polar_distance=float(np.linalg.norm(actual - positive)),
                    density_error=float(
                        np.linalg.norm(actual @ actual.conj().T - target @ target)
                    ),
                    skew=float(np.linalg.norm(actual - actual.conj().T) / 2),
                )
            err = float(np.linalg.norm(actual - target))
            lower, upper = err, err
        else:
            s = score(x, t, gamma, target=0.01)
            lower, upper = s["lower"], s["upper"]
        observer += perf_counter() - start
        rows.append(
            dict(
                t=t,
                lower=lower,
                upper=upper,
                bond=x.bond_dimension(),
                gates=len(jumps),
                max_fit=step_fit,
                discarded=step_cut,
                **diagnostic,
            )
        )
        if stop_on_miss and lower > 0.01:
            break
    if timing_only:
        return dict(
            n=n,
            gamma=gamma,
            provider=provider,
            order=order,
            active=active,
            fit=fit,
            cap=cap,
            steps=steps,
            gates=gates,
            reached=previous,
            peak_bond=peak_bond,
            discarded=truncation,
            evolution_s=evolution,
            evolution_cpu_s=cpu,
            rss_mib=memory_mib(),
        ), []
    upper = max(r["upper"] for r in rows)
    worst = max(rows, key=lambda r: r["upper"])
    peak_lower = max(r["lower"] for r in rows)
    values = dict(
        model="pump",
        n=n,
        gamma=gamma,
        active=active,
        fit=fit,
        cap=cap,
        dt=dt,
        horizon=horizon,
        provider=provider,
        order=order,
        buffer=buffer if cache else None,
        reached=rows[-1]["t"],
        passed=upper <= 0.01 and previous == horizon,
        peak_lower=peak_lower,
        peak_upper=upper,
        worst_t=worst["t"],
        terminal=rows[-1]["upper"],
        first_miss=next((r["t"] for r in rows if r["lower"] > 0.01), None),
        peak_bond=peak_bond,
        gates=gates,
        steps=len(rows) - 1,
        setup_s=setup,
        evolution_s=evolution,
        evolution_cpu_s=cpu,
        observer_s=observer,
        rss_mib=memory_mib(),
        max_fit=maxfit,
        discarded=truncation,
    )
    return values, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name, d in (("n", 8), ("active", 2), ("fit", 3), ("cap", 16), ("buffer", 1)):
        p.add_argument("--" + name, type=int, default=d)
    for name, d in (("gamma", 1.0), ("dt", 0.25), ("horizon", 8.0)):
        p.add_argument("--" + name, type=float, default=d)
    p.add_argument("--provider", choices=("root", "cache"), default="root")
    p.add_argument(
        "--order",
        choices=("bonds-first", "sites-first"),
        default="bonds-first",
        help="Which gain layer starts and ends each symmetric sweep",
    )
    p.add_argument("--stop-on-miss", action="store_true")
    p.add_argument(
        "--diagnose",
        action="store_true",
        help="Score polar-factor and physical errors on dense size-eight or smaller runs",
    )
    p.add_argument(
        "--timing-replay",
        action="store_true",
        help="Replay an existing tagged journal without its reference observer",
    )
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    opts = vars(a).copy()
    tag = opts.pop("tag")
    if opts.pop("timing_replay"):
        source = json.loads((OUT / f"pump_{tag}.json").read_text())["summary"]
        settings = {
            k: source[k]
            for k in ("n", "gamma", "active", "fit", "cap", "dt", "horizon", "provider")
        }
        result, _ = run(
            **settings,
            order=source.get("order", "bonds-first"),
            buffer=source["buffer"] or 0,
            timing_only=True,
        )
        for k in ("peak_bond", "steps", "gates", "reached", "discarded"):
            if not np.isclose(result[k], source[k], rtol=1e-10, atol=1e-12):
                raise ArithmeticError(f"timing replay disagrees with {tag} for {k}")
        dest = OUT / "pump_cost"
        dest.mkdir(exist_ok=True)
        (dest / f"{tag}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps(result), flush=True)
        return
    summary, rows = run(**opts)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"pump_{tag}.json"
    path.write_text(
        json.dumps(dict(summary=summary, rows=rows), indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
