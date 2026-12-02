"""Embedded Runge--Kutta evolution with transactional time and bond adaptation."""

from dataclasses import dataclass, field
from math import sqrt
from time import perf_counter
import numpy as np
from .solver import SolverConfig


@dataclass(frozen=True)
class Config:
    atol: float = 1e-5
    cap: int = 4
    max_cap: int = 32
    work_factor: float = 2.0
    opening: float = 1e-5
    step: float = 0.02
    max_dt: float = 0.5
    positivity: bool = True
    positivity_tol: float = 0.0
    adaptive_bond: bool = True
    adaptive_time: bool = True
    time_first: bool = True
    reuse_endpoint_force: bool = False
    integrator: str = "bs32"
    seconds: float = 120.0
    max_steps: int = 10000
    bond_fraction: float = 0.3
    solver: SolverConfig = field(default_factory=SolverConfig)

    def __post_init__(self):
        if (
            not np.isfinite(
                [
                    self.atol,
                    self.opening,
                    self.step,
                    self.max_dt,
                    self.work_factor,
                    self.seconds,
                    self.bond_fraction,
                ]
            ).all()
            or not np.isfinite(self.positivity_tol)
            or self.positivity_tol < 0
            or self.atol <= 0
            or self.cap < 1
            or self.max_cap < self.cap
            or self.opening < 0
            or self.step <= 0
            or self.max_dt <= 0
            or self.work_factor < 1
            or self.seconds <= 0
            or self.max_steps < 1
            or not 0 < self.bond_fraction < 1
            or self.integrator not in ("bs32", "heun")
        ):
            raise ValueError("invalid adaptive integration budgets")


def proposal(adapter, x, t, h, cap, c, prior, reuse=False, *, stages=None):
    """Lawson BS3(2) or Heun/Euler in t, or sqrt(t) after a separate opening."""
    if stages is None:
        stages = []
    cuts = []
    work = max(cap, int(np.ceil(c.work_factor * cap)))
    square_time = c.opening > 0
    s = sqrt(t) if square_time else t
    ds = h / (sqrt(t + h) + s) if square_time else h
    clock = lambda fraction: (
        (s + fraction * ds) ** 2 if square_time else t + fraction * h
    )
    has_linear = getattr(adapter, "lawson", True) and callable(
        getattr(adapter, "linear", None)
    )

    def transport(y, delta):
        return adapter.propagate(y, delta) if has_linear and delta > 0 else y

    def slope(y, fraction, seed):
        time = clock(fraction)
        if (
            fraction == 0
            and reuse
            and prior is not None
            and c.reuse_endpoint_force
            and c.integrator == "bs32"
        ):
            force, record = prior, dict(reused=True, iterations=0, matvecs=0)
        else:
            force, record = adapter.force(y, time, cap, work, c.solver, seed)
        stages.append(record)
        nonlinear = adapter.add(force, adapter.linear(y), -1.0) if has_linear else force
        return adapter.scale(
            nonlinear, 2 * (s + fraction * ds) if square_time else 1.0
        ), force

    def assemble(fraction, terms):
        end = clock(fraction)
        y = transport(x, end - t)
        for weight, start, k in terms:
            y = adapter.add(y, transport(k, end - clock(start)), ds * weight)
        out, cut = adapter.retract(y, cap)
        cuts.append(float(cut))
        return out

    k1, f1 = slope(x, 0.0, prior)
    if c.integrator == "heun":
        euler = assemble(1.0, [(1.0, 0.0, k1)])
        k2, f2 = slope(euler, 1.0, f1)
        high = assemble(1.0, [(0.5, 0.0, k1), (0.5, 1.0, k2)])
        low = euler
        final = f2
        order = 2
    else:
        middle = assemble(0.5, [(0.5, 0.0, k1)])
        k2, f2 = slope(middle, 0.5, f1)
        threequarters = assemble(0.75, [(0.75, 0.5, k2)])
        k3, f3 = slope(threequarters, 0.75, f2)
        high = assemble(1.0, [(2 / 9, 0.0, k1), (1 / 3, 0.5, k2), (4 / 9, 0.75, k3)])
        k4, final = slope(high, 1.0, f3)
        low = assemble(
            1.0,
            [(7 / 24, 0.0, k1), (0.25, 0.5, k2), (1 / 3, 0.75, k3), (0.125, 1.0, k4)],
        )
        order = 3
    return (
        high,
        final,
        dict(
            error=float(adapter.distance(high, low)),
            compression=max(cuts, default=0.0),
            stages=stages,
            order=order,
            work=work,
        ),
    )


def evolve(adapter, T, config=None, checkpoints=(), *, initial=None, start_time=0.0):
    """Stream accepted states and rejected receipts with the previous state intact.

    atol controls a local embedded estimate. Global signed accuracy is measured
    independently by benchmark observers, and is not guaranteed by this estimate.
    """
    c = config or Config()
    if (
        not np.isfinite(T)
        or T < 0
        or not np.isfinite(start_time)
        or not 0 <= start_time <= T
        or (start_time > 0 and initial is None)
        or (initial is not None and start_time == 0 and c.opening > 0)
        or any(not np.isfinite(q) or q < 0 or q > T for q in checkpoints)
    ):
        raise ValueError("invalid physical horizon or observation times")
    x = adapter.initial() if initial is None else initial
    t = float(start_time)
    cap = c.cap
    prior = None
    prior_cap = None
    elapsed = 0.0
    steps = 0
    rejections = 0
    positivity_checks = 0
    yield (
        t,
        x,
        dict(
            kind="initial" if t == 0 else "restart",
            accepted=True,
            bond=adapter.bond(x),
            cap=cap,
            seconds=0.0,
            stages=[],
        ),
    )
    if T == t:
        return
    width = min(c.step, T)
    opening = min(c.opening, T)
    stops = iter(sorted(set([float(v) for v in checkpoints if v > t] + [float(T)])))
    end = next(stops)
    while t < T:
        if t == end:
            end = next(stops)
        if elapsed >= c.seconds or steps + rejections >= c.max_steps:
            yield (
                t,
                x,
                dict(
                    kind="budget",
                    accepted=False,
                    stopped=True,
                    seconds=elapsed,
                    stages=[],
                ),
            )
            return
        h = min(end - t, opening if t == 0 and opening > 0 else width, c.max_dt)
        if h <= max(np.finfo(float).eps * t, 1e-16):
            yield (
                t,
                x,
                dict(
                    kind="step underflow",
                    accepted=False,
                    stopped=True,
                    seconds=elapsed,
                    stages=[],
                ),
            )
            return
        start = perf_counter()
        is_opening = t == 0 and opening > 0
        stages = []
        try:
            if is_opening:
                y, info = adapter.open(
                    h, cap, max(cap, int(np.ceil(c.work_factor * cap)))
                )
                cut = (
                    info["compression"]
                    if "compression" in info
                    else adapter.retract(y, cap)[1]
                )
                row = dict(
                    error=0.0,
                    compression=float(cut),
                    stages=stages,
                    order=2,
                    opening=info,
                )
                candidate_prior = None
            else:
                y, candidate_prior, row = proposal(
                    adapter,
                    x,
                    t,
                    h,
                    cap,
                    c,
                    prior,
                    reuse=prior_cap == cap,
                    stages=stages,
                )
            error = row["error"]
            compression = row["compression"]
            displacement = float(adapter.distance(x, y))
            negative = 0.0
            trigger = (
                displacement > 0.1
                or any(z.get("negative_curvature", False) for z in row["stages"])
                or steps % 8 == 0
            )
            if c.positivity and trigger:
                check = adapter.positivity(y)
                negative = float(check["negative"])
                positivity_checks += 1
                row["positivity"] = check
        except np.linalg.LinAlgError as exc:
            if not c.adaptive_time:
                raise
            elapsed += perf_counter() - start
            rejections += 1
            if is_opening:
                opening = h * 0.5
            else:
                width = h * 0.5
            yield (
                t,
                x,
                dict(
                    kind="opening" if is_opening else "step",
                    accepted=False,
                    reason="factorization failure",
                    detail=str(exc),
                    proposed=t + h,
                    h=h,
                    cap=cap,
                    bond=adapter.bond(x),
                    seconds=elapsed,
                    stages=stages,
                    positivity_checks=positivity_checks,
                ),
            )
            continue
        elapsed += perf_counter() - start
        finite = np.isfinite([error, compression, displacement, negative]).all()
        time_ok = error <= c.atol or not c.adaptive_time
        bond_ok = compression <= c.bond_fraction * c.atol
        sign_limit = c.positivity_tol or 10 * c.atol
        sign_ok = negative <= sign_limit
        accepted = finite and time_ok and sign_ok and (bond_ok or not c.adaptive_bond)
        row.update(
            kind="opening" if is_opening else "step",
            accepted=bool(accepted),
            proposed=t + h,
            h=h,
            cap=cap,
            bond=adapter.bond(y),
            displacement=displacement,
            seconds=elapsed,
            positivity_checks=positivity_checks,
            negative=negative,
        )
        if accepted:
            x, prior = y, candidate_prior
            prior_cap = cap
            t = (
                end
                if end - (t + h) <= 32 * np.finfo(float).eps * max(abs(end), 1e-20)
                else t + h
            )
            steps += 1
            factor = (
                2.0
                if error == 0
                else np.clip(0.9 * (c.atol / error) ** (1 / row["order"]), 0.3, 2.0)
            )
            if t == h and opening > 0:
                width = min(c.step, max(h, 1e-6) * 2) if c.adaptive_time else c.step
            elif c.adaptive_time:
                width = h * factor
            yield t, x, row
        else:
            rejections += 1
            if not finite:
                row.update(reason="nonfinite proposal", stopped=True)
            elif c.time_first and not time_ok and sign_ok:
                # A large trial step can inflate its temporary rank. Resolve
                # time error before interpreting its discarded weight as a
                # need for permanently more expensive tensors.
                row["reason"] = "time error before bond growth"
                width = h * np.clip(
                    0.8 * (c.atol / error) ** (1 / row["order"]), 0.1, 0.8
                )
            elif c.adaptive_bond and not bond_ok:
                if cap < c.max_cap:
                    cap = min(c.max_cap, max(cap + 2, int(np.ceil(1.5 * cap))))
                    row["reason"] = "increase bond"
                else:
                    row["reason"] = "compression at maximum bond"
                    if t == 0 and opening > 0:
                        opening = h * 0.5
                    else:
                        width = h * 0.5
            else:
                row["reason"] = "positivity" if not sign_ok else "time error"
                if not sign_ok and adapter.positivity(x)["negative"] > sign_limit:
                    row.update(
                        reason="incoming sign probe exceeds budget", stopped=True
                    )
                factor = (
                    0.5
                    if error == 0 or not sign_ok
                    else np.clip(0.8 * (c.atol / error) ** (1 / row["order"]), 0.1, 0.8)
                )
                if t == 0 and opening > 0:
                    opening = h * factor
                else:
                    width = h * factor
            yield t, x, row
            if row.get("stopped"):
                return
