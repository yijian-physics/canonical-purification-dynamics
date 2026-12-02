"""Connected root-only integrator for S120 with interchangeable force solvers."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from factor_tdvp.tangent_solver import tn
from cp_accuracy_refinement import hermitian_round
from ..coherent_long_time import tdvp
from ..vacuum_spatial_tdvp.spin_native import native_open
from ..vacuum_spatial_tdvp.spin_balance import balance

OBS = (1 / 1024, 1 / 256, 0.01, 0.03125, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


@dataclass(frozen=True)
class Config:
    n: int
    arm: str
    cap: int
    work: int
    mesh: float
    target: float
    opening: float = 1 / 1024
    order: int = 4
    rk: int = 4
    iterations: int = 32
    metric: str = "product"
    shift: float = 0.0001
    rtol: float = 1e-6
    balanced: bool = True
    plateau: bool = True
    policy: str = "matched"
    rep: int = 0
    budget: float = 100.0
    witness: str = "none"
    strict: float = 0.0
    adaptive: bool = False
    min_cap: int = 4
    assist: bool = False
    every: bool = True
    chart: str = "native"
    range_check: str = "bound"
    relative: float = 0.0
    speed_guard: bool = False
    fallback_metric: str = ""
    lean_balance: bool = False


def propose(x, t, h, cap, prior, cfg):
    """Lawson midpoint/RK4 in sqrt(t); every force sees only its own stage root."""
    from .forces import solve_force

    stages = []
    scale = tdvp.scaled_length(x.n)

    def increment(y, warm, clock):
        tick = perf_counter()
        source = tdvp.generator(tdvp.multiply(y, y))
        build = perf_counter() - tick
        kwargs = dict(
            work=cfg.work,
            force_cap=max(cap, min(cfg.work, 2 * cap)),
            maxiter=cfg.iterations,
            rtol=cfg.rtol,
            shift=cfg.shift / scale,
            prior=warm,
        )
        if cfg.chart != "native":
            kwargs["chart"] = cfg.chart
        if cfg.range_check != "bound":
            kwargs["range_check"] = cfg.range_check
        try:
            f, report = solve_force(y, source, cfg.arm, metric=cfg.metric, **kwargs)
        except ValueError as exc:
            if not cfg.fallback_metric or "local-spectrum requires" not in str(exc):
                raise
            retry = perf_counter()
            f, report = solve_force(
                y, source, cfg.arm, metric=cfg.fallback_metric, **kwargs
            )
            report = dict(
                report,
                metric_fallback=cfg.fallback_metric,
                probe_seconds=retry - tick - build,
            )
        report = dict(report, source_seconds=build)
        if cfg.speed_guard:
            # Hermitian dilation of the Gaussian Stinespring amplitudes gives
            # ||d sqrt(rho)/d sqrt(t)||_F <= 2 sqrt(N) for this preparation.
            speed = tn.norm(f)
            clip = min(1.0, np.sqrt(cfg.n / clock) / max(speed, 1e-300))
            report.update(speed_scale=clip, unclipped_speed=speed)
            if clip < 1.0:
                f = tn.scale(f, clip)
                physical = tn.add(tdvp.multiply(y, f), tdvp.multiply(f, y))
                residual = tn.add(physical, source, beta=-1.0)
                from ..spcg_galerkin_scaling.projected_solver import Problem

                frame = Problem(y, y, "none", 1e-12).space
                report["full_before_clip"] = report["full_residual"]
                report["projected_before_clip"] = report["projected_residual"]
                report["full_residual"] = tn.norm(residual)
                report["projected_residual"] = float(
                    np.linalg.norm(frame.encode(residual))
                )
        stages.append(report)
        return tn.add(f, tdvp.generator(y), beta=-1), f

    def retract(y):
        return hermitian_round(y, cap, normalize=True)

    s = np.sqrt(t)
    ds = h / (s + np.sqrt(t + h))
    mid = s + ds / 2
    hm = (mid - s) * (mid + s)
    if cfg.assist and prior is None:
        # One-term short-time expansion of the root. The vacuum is known.
        prior = tn.scale(tn.add(x, tdvp.initial(cfg.n), beta=-1), 0.5 / t)
    g1, f1 = increment(x, prior, t)
    x2 = retract(tdvp.channel(tn.add(x, g1, beta=s * ds), hm))
    g2, f2 = increment(x2, f1, mid * mid)
    if cfg.rk == 2:
        result = retract(
            tn.add(tdvp.channel(x, h), tdvp.channel(g2, h - hm), beta=2 * mid * ds)
        )
        return result, f2, stages
    if cfg.rk != 4:
        raise ValueError("RK order must be 2 or 4")
    x3 = retract(tn.add(tdvp.channel(x, hm), g2, beta=mid * ds))
    g3, f3 = increment(x3, f2, mid * mid)
    x4 = retract(
        tn.add(tdvp.channel(x, h), tdvp.channel(g3, h - hm), beta=2 * mid * ds)
    )
    g4, f4 = increment(x4, f3, t + h)
    z = tdvp.cut(tdvp.channel(tn.add(x, g1, beta=s * ds / 3), h), cfg.work)
    z = tdvp.cut(tn.add(z, tdvp.channel(g2, h - hm), beta=2 * mid * ds / 3), cfg.work)
    z = tdvp.cut(tn.add(z, tdvp.channel(g3, h - hm), beta=2 * mid * ds / 3), cfg.work)
    return retract(tn.add(z, g4, beta=(s + ds) * ds / 3)), f4, stages


def plateau_step(x):
    diag = tdvp.apply_diagonal(
        x, [np.array([1.0, 0.0, 0.0, 1.0]).reshape(1, 4, 1)] * x.n
    )
    off = tn.distance(x, diag)
    return 4.0 if off < 1e-8 else (0.7 if off < 1e-4 else 0.0)


def evolve(cfg):
    from .spin_ledger import segment

    tick = perf_counter()
    x = tdvp.initial(cfg.n)
    t = 0.0
    states = {t: x}
    rows = [dict(kind="vacuum", t=t, bond=x.bond_dimension())]
    force = None
    ledger = (0.0, 0.0)
    witness = None
    cert_on = bool(cfg.strict) or cfg.witness != "none"
    cap = min(cfg.cap, cfg.min_cap) if cfg.adaptive else cfg.cap

    def accepted(x0, y, dt, prev, factor, refresh):
        return (
            segment(x0, y, dt, prev, factor, cfg.witness, refresh)
            if cert_on
            else (prev, factor, {})
        )

    y, opening = native_open(cfg.n, cfg.opening, cfg.order, cap)
    # Grow the opening bond if the physically constructed opening is cut.
    if cfg.adaptive:
        while opening["opening_tt_tail"] > 1e-5 and cap < cfg.cap:
            cap = min(cfg.cap, 2 * cap)
            y, opening = native_open(cfg.n, cfg.opening, cfg.order, cap)
    ledger1, w1, cert = accepted(x, y, cfg.opening, ledger, witness, True)
    if cfg.strict and cert["upper"] > cfg.strict:
        rows.append(dict(kind="rejected_opening", t=0.0, h=cfg.opening, **cert))
        return states, rows, "opening certificate"
    x = y
    t = cfg.opening
    ledger = ledger1
    witness = w1
    rows.append(
        dict(
            kind="opening",
            t=t,
            bond=x.bond_dimension(),
            cap=cap,
            seconds=perf_counter() - tick,
            **opening,
            **cert,
        )
    )
    states[t] = x
    count = 0
    stops = sorted({cfg.target, *[z for z in OBS if t < z <= cfg.target]})
    for stop in stops:
        while t < stop - 1e-14:
            if perf_counter() - tick >= cfg.budget:
                states[t] = x
                return states, rows, "wall budget"
            h = min((np.sqrt(t) + 0.034 * cfg.mesh) ** 2 - t, 0.16 * cfg.mesh)
            if cfg.relative and t < 0.125:
                h = min(h, t * ((1 + cfg.relative) ** 2 - 1))
            if cfg.plateau and t >= 1:
                h = max(h, plateau_step(x))
            h = min(h, stop - t)
            for retry in range(6):
                try:
                    y, new_force, stages = propose(x, t, h, cap, force, cfg)
                    change = 0.0
                    if cfg.balanced:
                        if cfg.lean_balance:
                            from .spin_balance import balanced

                            y, b = balanced(y, cap)
                        else:
                            y, b = balance(y, cap)
                        change = b["displacement"]
                    else:
                        b = {}
                    led, fac, diag = accepted(x, y, h, ledger, witness, count % 4 == 0)
                except (ArithmeticError, ValueError, np.linalg.LinAlgError) as ex:
                    states[t] = x
                    rows.append(
                        dict(
                            kind="stopped",
                            t=t,
                            h=h,
                            reason=str(ex),
                            seconds=perf_counter() - tick,
                        )
                    )
                    return states, rows, "numerical limit"
                end = t + h
                if abs(end - stop) < 1e-13:
                    end = stop
                if cfg.strict and diag["upper"] > cfg.strict:
                    rows.append(dict(kind="rejected", t=t, h=h, stages=stages, **diag))
                    h /= 2
                    continue
                x, force, ledger, witness = y, new_force, led, fac
                t = end
                count += 1
                rows.append(
                    dict(
                        kind="tdvp",
                        t=t,
                        h=h,
                        cap=cap,
                        bond=x.bond_dimension(),
                        stages=stages,
                        balance=b,
                        balance_displacement=change,
                        seconds=perf_counter() - tick,
                        **diag,
                    )
                )
                if cfg.every or t == stop:
                    states[t] = x
                if (
                    cfg.adaptive
                    and cap < cfg.cap
                    and t < 1
                    and max(a["full_residual"] for a in stages) * h > 2e-4
                ):
                    cap = min(cfg.cap, 2 * cap)
                if cfg.adaptive and cap > cfg.min_cap and t > 1:
                    trial = hermitian_round(x, max(cfg.min_cap, cap // 2))
                    if tn.distance(trial, x) < 1e-10:
                        cap = max(cfg.min_cap, cap // 2)
                break
            else:
                states[t] = x
                return states, rows, "certificate ceiling"
    return states, rows, "complete"
