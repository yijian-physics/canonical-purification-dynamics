"""Transactional signed-error control for the two coherent physical-site solvers."""

from dataclasses import dataclass
from math import sqrt
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn, mpo
from ..root_only_certified.trace_bounds import added, fro
from . import sector_channel, spin_enclosure


@dataclass(frozen=True)
class Control:
    target: float = 1e-3
    blocks: tuple = (8, 32)
    shell_degree: int = 3
    square_limit: int = 256
    retries: int = 4
    anchor: bool = True
    seed_first: bool = False
    continuous: bool = False
    parity: bool = True
    stationary: bool = False
    seconds: float = 120.0

    def __post_init__(self):
        if not (
            np.isfinite(self.target)
            and self.target > 0
            and self.retries >= 0
            and self.blocks
            and all(isinstance(b, int) and b >= 1 for b in self.blocks)
            and self.shell_degree >= 0
            and self.square_limit > 0
            and self.seconds > 0
        ):
            raise ValueError("invalid accuracy or certificate budgets")


def anti(x):
    return 0.5 * fro(added([(1.0, x.tensors), (-1.0, mpo.adjoint(x).tensors)]))


def checked_interval(lower, upper):
    if not np.isfinite(lower) or not np.isfinite(upper) or not 0 <= lower <= upper:
        raise ArithmeticError("invalid signed-error interval")
    return lower, upper


def trial(model, anchors, y, target_time, c):
    """Try increasing certificate resolution on exactly the same proposed state."""
    lower = 0.0
    upper = float("inf")
    checks = []
    if model == "spin" and c.stationary:
        row = spin_enclosure.stationary(y, target_time)
        lower, upper = checked_interval(row["lower"], row["upper"])
        checks.append(dict(type="stationary", **row))
        if upper <= c.target or lower > c.target:
            return lower, upper, checks
    for limit in c.blocks:
        for t, x, error, skew in anchors:
            h = target_time - t
            if model == "spin" and c.parity:
                variants = [
                    (
                        "parity",
                        lambda: spin_enclosure.local(
                            x, y, h, block_limit=limit, square_limit=c.square_limit
                        ),
                    )
                ]
            elif model == "spin":
                variants = [
                    (
                        "particles",
                        lambda: sector_channel.local(
                            model,
                            x,
                            y,
                            h,
                            degree=c.shell_degree,
                            size_limit=limit,
                            square_limit=c.square_limit,
                        ),
                    )
                ]
            else:
                variants = [
                    (
                        name,
                        lambda holes=flag: sector_channel.local(
                            model,
                            x,
                            y,
                            h,
                            degree=c.shell_degree,
                            size_limit=limit,
                            square_limit=c.square_limit,
                            holes=holes,
                        ),
                    )
                    for name, flag in (("particles", False), ("holes", True))
                ]
            for name, check in variants:
                if x.bond_dimension() ** 2 > c.square_limit:
                    checks.append(
                        dict(
                            anchor_time=t,
                            limit=limit,
                            type=name,
                            skipped="square-bond budget",
                            space=0,
                        )
                    )
                    continue
                row = check()
                checked_interval(row["lower"], row["upper"])
                # D(XX†,rho) <= ||X-sqrt(rho)|| + sqrt(2)||skew(X)||.
                allowance = error + sqrt(2) * skew
                lo = max(0.0, row["lower"] - allowance)
                hi = row["upper"] + allowance
                lower = max(lower, lo)
                upper = min(upper, hi)
                checked_interval(lower, upper)
                checks.append(dict(anchor_time=t, limit=limit, type=name, **row))
                if upper <= c.target or lower > c.target:
                    return lower, upper, checks
    if not np.isfinite(upper):
        raise ValueError("certificate square-bond budget exhausted")
    return lower, upper, checks


def evolve(model, cfg, horizon, control, checkpoints=()):
    """Yield accepted roots and rejection receipts; failed proposals keep the previous root.

    The public continuous option bounds the linear interpolation between accepted
    tensor roots. Otherwise the global signed target applies at every accepted time.
    """
    from . import pump, spin

    if model not in ("spin", "pump") or not np.isfinite(horizon) or horizon < 0:
        raise ValueError("unknown model or invalid horizon")
    times = [float(t) for t in checkpoints]
    if any(not np.isfinite(t) or t < 0 or t > horizon for t in times):
        raise ValueError("invalid checkpoint")
    x = tn.vacuum(cfg.n) if model == "pump" else spin.initial(cfg)
    start = perf_counter()
    seed = (0.0, x, 0.0, 0.0)
    current = seed
    prior = None
    yield 0.0, x, dict(kind="initial", accepted=True, upper=0.0, peak=0.0)
    peak = 0.0
    rate = 4 * (cfg.n - 1) if model == "pump" else 8 * (cfg.n - 1) + 4
    t = 0.0
    for end in sorted(set([horizon] + times)):
        while t < end:
            if t == 0:
                h = min(cfg.opening, end)
            elif model == "pump":
                s = sqrt(t)
                ds = min(cfg.relative * s, cfg.mesh)
                h = min(end - t, ds * (2 * s + ds), cfg.max_dt)
            else:
                h = min(end - t, 0.16 * cfg.mesh, (sqrt(t) + 0.034 * cfg.mesh) ** 2 - t)
                if t < 0.125:
                    h = min(h, t * cfg.relative * (2 + cfg.relative))
                if cfg.plateau and t >= 1:
                    h = min(end - t, max(h, spin.plateau_step(x)))
            if control.continuous:
                # Reserve part of the tolerance for endpoint error.
                h = min(h, control.target**2 / (2 * rate))
            for attempt in range(control.retries + 1):
                attempt_start = perf_counter()
                if attempt_start - start > control.seconds or h <= 0 or t + h == t:
                    yield t, x, dict(kind="budget", accepted=False, stopped=True)
                    return
                if t == 0:
                    if model == "pump":
                        y, physical = pump.prepare(cfg, h)
                    else:
                        y, _, physical = spin.opening(cfg, h)
                    new_prior = None
                elif model == "pump":
                    y, physical = pump.step(cfg, t, x, h)
                    new_prior = None
                else:
                    y, new_prior, physical = spin.step(x, t, h, cfg, prior)
                evolved = perf_counter()
                t1 = end if h == end - t else t + h
                anchors = [current]
                if control.anchor and t > 0:
                    anchors = [seed, current] if control.seed_first else [current, seed]
                try:
                    lo, hi, checks = trial(model, anchors, y, t1, control)
                except ValueError as exc:
                    if "square-bond budget" not in str(exc):
                        raise
                    yield (
                        t,
                        x,
                        dict(
                            kind="certificate work limit",
                            accepted=False,
                            stopped=True,
                            proposed=t1,
                            reason=str(exc),
                        ),
                    )
                    return
                segment = max(current[2], hi) + sqrt(rate * h / 2)
                bound = segment if control.continuous else hi
                accepted = np.isfinite(bound) and bound <= control.target
                row = dict(
                    kind="opening" if t == 0 else "step",
                    accepted=bool(accepted),
                    proposed=t1,
                    lower=lo,
                    upper=hi,
                    linear_segment=segment,
                    checks=checks,
                    evolution_seconds=evolved - attempt_start,
                    check_seconds=perf_counter() - evolved,
                    bond=y.bond_dimension(),
                    peak=max(peak, bound) if accepted else peak,
                    attempts=attempt + 1,
                    stages=len(physical.get("stages", [])),
                )
                if accepted:
                    x, prior, t = y, new_prior, t1
                    current = (t, x, hi, anti(x))
                    peak = row["peak"]
                    yield t, x, row
                    break
                row["reason"] = (
                    "measured failure" if lo > control.target else "bound unresolved"
                )
                row["stopped"] = attempt == control.retries
                yield t, x, row
                if row["stopped"]:
                    return
                h *= 0.5
