"""Polynomial-cost S-II-P on the physical odd ring, including a root-only defect gate."""

from dataclasses import dataclass
from time import perf_counter
from fractions import Fraction

import numpy as np
from scipy.sparse.linalg import LinearOperator, lsmr

from ..root_only_certified import ring_tt as tt
from ..root_only_certified.ring_solver import Frame, cg
from .ring_channel import relative_root, source, generator
from .ring_certificate import local_bound, initial_distance
from .ring_fused import rhs as fused_rhs


@dataclass(frozen=True)
class Config:
    n: int = 6
    alpha: float = 0.44
    cap: int = 8
    work: int = 16
    h: float = 0.10
    T: float = 2.0
    iterations: int = 24
    rtol: float = 1e-8
    metric: str = "identity"
    warm: bool = True
    direct: bool = False
    fused: bool = True
    max_proposals: int = 100000
    order: int = 4
    visits: int = 32
    certificate_order: int = 5
    certificate_work: int = 24
    target: float = 0.001
    arithmetic: str = "float"
    continuous: bool = False
    retries: int = 6

    def __post_init__(self):
        if (
            self.n < 3
            or self.direct
            and self.fused
            or self.cap < 2
            or self.work < 2
            or self.h <= 0
            or self.T < 0
            or not 0 <= self.alpha <= 1
            or self.iterations < 1
            or self.rtol <= 0
            or self.visits < 0
            or self.order not in (2, 4)
            or self.metric not in ("identity", "product")
            or self.retries < 0
            or self.max_proposals < 1
            or self.certificate_order < 0
            or self.certificate_work < 2
            or self.target < 0
            or self.arithmetic not in ("float", "outward")
            or (self.target or self.continuous)
            and not self.certificate_order
        ):
            raise ValueError("Invalid ring settings")


def velocity(x, prior, c):
    """Scale both sides by the same factor; solve entirely in tangent coordinates."""
    scaled = relative_root(x)
    lo, _, nodes = tt.positivity(scaled, threshold=0.0, visits=c.visits)
    frame = Frame(x)
    if c.fused:
        rhs, source_radius, peak = fused_rhs(frame, x, c.alpha, c.work)
    else:
        b, source_radius, peak = source(x, c.alpha, c.work, compress=not c.direct)
        rhs = frame.encode(b)
    count = 0

    def action(v):
        nonlocal count
        count += 1
        return 2 * frame.encode(frame.decode(v), scaled.a)

    if lo > 0:
        if c.metric == "product":
            weights = [w.reshape(1, 2, 1) for w in tt.weights(x)]
            pre = lambda v: frame.encode(frame.decode(v), weights)
        else:
            pre = lambda v: v
        seed = frame.encode(prior) if c.warm and prior is not None else None
        v, k, res = cg(action, rhs, pre, c.rtol, 4e-15, c.iterations, seed)
        solver = "pcg-" + c.metric
    else:
        # A bounded search can be inconclusive even for a positive root. Use
        # a zero-start least-squares solve of precisely the symmetric K.
        op = LinearOperator(
            (frame.dimension,) * 2, matvec=action, rmatvec=action, dtype=float
        )
        v, _, k, *_ = lsmr(
            op, rhs, atol=c.rtol * 0.01, btol=c.rtol, conlim=0, maxiter=c.iterations
        )
        res = np.linalg.norm(rhs - action(v))
        solver = "lsmr"
    raw = frame.decode(v)
    radial = float(frame.encode(x) @ v)
    force, cut = tt.rounded(tt.add(raw, x, -radial), c.work)
    if c.direct or c.fused:
        # Project directly from the exact MPO action on the work-capped square.
        # Its full residual is independently covered by a local channel check when enabled.
        post_res = float(np.linalg.norm(rhs - 2 * frame.encode(force, scaled.a)))
        full = None
    else:
        defect = tt.add(b, tt.had(scaled, force), -2.0)
        post_res = float(np.linalg.norm(frame.encode(defect)))
        full = float(tt.stable_norm(defect) + source_radius)
        peak = max(peak, defect.bond)
    return force, dict(
        iterations=int(k),
        matvecs=count,
        solver=solver,
        dimension=frame.dimension,
        range_lower=float(lo),
        sign_nodes=int(nodes),
        source_radius=source_radius,
        resolved_projected_upper=float(res + source_radius),
        projected_upper=post_res + source_radius,
        physical_upper=full,
        radial=radial,
        force_cut=cut,
        peak_bond=max(peak, raw.bond + x.bond),
    )


def step(x, prior, h, c):
    """One projected RK proposal; return stored endpoint, reusable force, and work."""
    if h <= 0:
        raise ValueError("A positive physical step is required")
    stages = []
    cuts = []

    def stage(state, seed):
        f, r = velocity(state, seed, c)
        stages.append(r)
        return f

    def retract(state):
        u, l = tt.rounded(state, c.cap, normalize=True)
        cuts.append(l)
        return u

    k1 = stage(x, prior)
    k2 = stage(retract(tt.add(x, k1, h / 2)), k1)
    if c.order == 2:
        return retract(tt.add(x, k2, h)), k2, dict(stages=stages, cuts=cuts)
    k3 = stage(retract(tt.add(x, k2, h / 2)), k2)
    k4 = stage(retract(tt.add(x, k3, h)), k3)
    out = x
    for k, w in ((k1, 1), (k2, 2), (k3, 2), (k4, 1)):
        out = tt.add(out, k, h * w / 6)
    return retract(out), k4, dict(stages=stages, cuts=cuts)


def evolve(c, checkpoints=()):
    """Yield (time, root, receipt), including the preparation and rejected proposals.

    Accepted endpoint states can be streamed without storing a history. A rejected
    row contains the current accepted root and all work spent on the candidate.
    """
    x = tt.uniform(c.n)
    prior = None
    outward = c.arithmetic == "outward" and c.certificate_order > 0
    if outward:
        from .ring_rational import initial_upper, local
        from ..root_only_certified.rational_ring import sqrt_bounds
        from ..root_only_certified.rational_ring import up_decimal

        unsigned = initial_upper(x)
    else:
        unsigned = initial_distance(x) if c.certificate_order else 0.0
    initial = dict(
        accepted=True,
        kind="initial",
        signed_upper=float(unsigned) if c.certificate_order else None,
    )
    if outward:
        initial["outward_decimal"] = up_decimal(unsigned)
    last_signed = unsigned
    global_limit = Fraction(str(c.target)) if outward else c.target
    if c.target and unsigned > global_limit:
        initial.update(accepted=False, reason="initial_budget", stopped=True)
        yield 0.0, x, initial
        return
    yield 0.0, x, initial
    t = 0.0
    width = c.h
    rejects = 0
    proposals = 0
    ends = sorted({c.T, *[v for v in checkpoints if 0 < v < c.T]})
    for end in ends:
        while t < end:
            if proposals >= c.max_proposals or t + width == t:
                yield t, x, dict(accepted=False, reason="step_limit", stopped=True)
                return
            proposals += 1
            tick = perf_counter()
            h = min(width, end - t)
            after = end if h == end - t else t + h
            token = tt.FAST_REDUCE.set(True)
            try:
                y, new, r = step(x, prior, h, c)
                elapsed = perf_counter() - tick
                cert = {}
                if outward:
                    increment, neg = local(
                        x,
                        y,
                        Fraction(after) - Fraction(t),
                        c.alpha,
                        c.certificate_work,
                        c.certificate_order,
                    )
                    nxt = unsigned + increment
                    bound = nxt + 2 * neg
                    cert = dict(
                        local=float(increment),
                        negative_upper=float(neg),
                        outward_decimal=up_decimal(bound),
                        signed_upper=float(up_decimal(bound)),
                    )
                elif c.certificate_order:
                    cert = local_bound(
                        x,
                        y,
                        h,
                        c.alpha,
                        c.certificate_work,
                        c.certificate_order,
                        c.visits,
                    )
                    nxt = unsigned + cert["local"]
                    bound = nxt + 2 * cert["negative_upper"]
                    cert["signed_upper"] = bound
                if c.certificate_order:
                    if outward:
                        variation = sqrt_bounds(
                            c.n * (Fraction(after) - Fraction(t)) / 2
                        )[1]
                    else:
                        variation = np.sqrt(c.n * (after - t) / 2)
                    segment = max(last_signed, bound) + variation
                    cert["segment_upper"] = (
                        float(up_decimal(segment)) if outward else float(segment)
                    )
            finally:
                tt.FAST_REDUCE.reset(token)
            r.update(
                **cert,
                kind="smooth",
                h=h,
                force_seconds=elapsed,
                seconds=perf_counter() - tick,
                root_bond=y.bond,
                generator_bond=generator(c.n, c.alpha).bond,
            )
            ceiling = (
                Fraction(str(c.target)) * Fraction(after) / Fraction(c.T)
                if outward
                else c.target * after / c.T
            )
            if c.target and (
                bound > ceiling or (c.continuous and segment > global_limit)
            ):
                rejects += 1
                r.update(
                    accepted=False,
                    reason="certificate_budget",
                    stopped=rejects > c.retries,
                )
                yield t, x, r
                if r["stopped"]:
                    return
                width = h / 2
                continue
            if c.certificate_order:
                unsigned = nxt
                last_signed = bound
            t, x, prior = after, y, new
            r["accepted"] = True
            yield t, x, r
            width = min(c.h, 1.25 * width)
            rejects = 0
