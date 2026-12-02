"""Fixed-bond physical S-II-P for the open S120 interval, started at the polarized vacuum."""

from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import LinearOperator, minres
from factor_tdvp.tangent_solver import tn, mpo
from cp_accuracy_refinement import hermitian_round
from ..coherent_long_time import tdvp
from ..optimized_comparison.spin_balance import balanced
from ..optimized_comparison.spin_evolution import OBS, plateau_step
from ..spcg_galerkin_scaling.projected_solver import Problem
from .spin_open import opening as _opening


@dataclass(frozen=True)
class Config:
    n: int = 4
    cap: int = 6
    work: int = 12
    target: float = 0.125
    opening: float = 2**-10
    window: int = 3
    factor_cap: int = 6
    single: bool = True
    mesh: float = 1.0
    relative: float = 0.24
    iterations: int = 24
    rtol: float = 1e-6
    damping: float = 1e-5
    metric: str = "product"
    solver: str = "arnoldi"
    adaptive_krylov: bool = True
    rk: int = 2
    balance: bool = True
    warm: bool = True
    full_audit: bool = True
    excitation_until: float = 0.0
    trust: float = 0.0
    plateau: bool = True
    budget: float = 120.0

    def __post_init__(self):
        if not (
            2 <= self.n <= 512
            and self.cap >= 1
            and self.work >= self.cap
            and self.factor_cap >= 1
            and 1 <= self.window <= 5
            and self.target > 0
            and self.opening > 0
            and self.mesh > 0
            and self.relative > 0
            and self.iterations >= 1
            and 0 < self.rtol < 1
            and self.damping > 0
            and self.metric in ("identity", "jacobi", "product", "counter")
            and self.excitation_until >= 0
            and self.trust >= 0
            and self.solver in ("arnoldi", "doubled")
            and self.rk in (1, 2, 4)
            and self.budget > 0
        ):
            raise ValueError("invalid S120 numerical parameters")


def initial(cfg):
    return tdvp.initial(cfg.n)


def opening(cfg, h=None):
    h = min(cfg.opening, cfg.target) if h is None else h
    return _opening(cfg.n, h, cfg.cap, cfg.window, cfg.factor_cap, cfg.single)


def metric(problem, name):
    if name != "counter":
        return problem.metric(name)
    from ..optimized_comparison.spin_metric import count_ops
    from ..projected import _COORDS
    from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action

    ops = [
        np.einsum("ps,asit,qi->apqt", _COORDS.conj(), a, _COORDS, optimize=True)
        for a in count_ops(problem.x)
    ]
    frame = problem.space.frame

    def apply(v):
        return encode_action(frame, ops, frame.decode(v)).real

    return apply


def velocity(x, cfg, prior=None, t=None):
    """Approximate argmin ||Kv-b||²+mu²||v||² in native physical-site coordinates."""
    sq = tdvp.multiply(x, x)
    source = tdvp.generator(sq)
    prob = Problem(x, x, "none", 1e-12)
    b = prob.space.encode(source)
    d = len(b)
    # Transform the scalar scale with physical volume without materializing the identity.
    mu = np.exp2(-0.5 * cfg.n) * cfg.damping

    pre = metric(prob, cfg.metric)
    analytic = bool(t is not None and 0 < t <= cfg.excitation_until)
    if analytic:
        from .spin_predict import excitation_prior

        base = prob.space.encode(excitation_prior(x, t, cfg.work))
    else:
        base = (
            prob.space.encode(prior) if cfg.warm and prior is not None else np.zeros(d)
        )
    calls = [0]

    def count(_):
        calls[0] += 1

    # Solve the correction with a fresh initial residual, even near a plateau.
    if cfg.solver == "doubled":

        def action(z):
            u, v = z[:d], z[d:]
            return np.r_[mu * u + prob.apply(v), prob.apply(u) - mu * v]

        shape = (2 * d, 2 * d)
        op = LinearOperator(shape, matvec=action, dtype=float)
        m = (
            None
            if cfg.metric == "identity"
            else LinearOperator(
                shape, matvec=lambda z: np.r_[pre(z[:d]), pre(z[d:])], dtype=float
            )
        )
        rhs = np.r_[np.zeros(d), b]
        warm = np.r_[base, np.zeros(d)]
        remainder = rhs - action(warm) if np.any(base) else rhs
        correction, info = minres(
            op,
            remainder,
            M=m,
            maxiter=cfg.iterations,
            rtol=cfg.rtol * 0.03,
            callback=count,
        )
        v = base + correction[:d]
    else:
        from .spin_krylov import regularized_arnoldi

        v, calls[0] = regularized_arnoldi(
            prob.apply, pre, b, base, mu, cfg.iterations, cfg.rtol, cfg.adaptive_krylov
        )
        info = 0 if calls[0] < cfg.iterations else cfg.iterations
    trust_scale = 1.0
    if analytic and cfg.trust:
        correction = v - base
        trust_scale = min(
            1.0,
            cfg.trust * np.linalg.norm(base) / max(1e-300, np.linalg.norm(correction)),
        )
        v = base + trust_scale * correction
    krylov = np.linalg.norm(prob.apply(v) - b)
    radial = prob.space.encode(x) @ v
    f = hermitian_round(tn.add(prob.space.decode(v), x, beta=-radial), cfg.work)
    # The force cut may leave the variation space. Audit the force actually used.
    if cfg.full_audit:
        left = tdvp.multiply(x, f)
        residual = tn.add(tn.add(left, mpo.adjoint(left)), source, beta=-1)
        projected = float(np.linalg.norm(prob.space.encode(residual)))
        full = tn.norm(residual)
    else:
        from ..projected import _COORDS, _transform
        from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action

        image = (
            2
            * encode_action(
                prob.space.frame, prob.ops, _transform(f, _COORDS.conj())
            ).real
        )
        projected = float(np.linalg.norm(image - b))
        full = None
    return f, dict(
        dimension=d,
        matvecs=prob.matvecs,
        iterations=calls[0],
        projected=projected,
        full=full,
        source=tn.norm(source),
        precut=float(krylov),
        info=int(info),
        damping=mu,
        analytic=analytic,
        trust_scale=trust_scale,
        warm=bool(np.any(base)),
        radial=float(radial),
        source_bond=source.bond_dimension(),
        force_bond=f.bond_dimension(),
        tangent_bond=prob.work_bond,
    )


def step(x, t, h, cfg, prior=None):
    """One proposal from an immutable incoming root; returns (candidate, prior, receipt)."""
    if not (t > 0 and h > 0):
        raise ValueError("the open range needs a positive time and step")
    stages = []

    def g(y, warm, clock):
        f, r = velocity(y, cfg, warm, clock)
        stages.append(r)
        return tn.add(f, tdvp.generator(y), beta=-1), f

    def retract(y):
        return hermitian_round(y, cfg.cap, normalize=True)

    s = np.sqrt(t)
    ds = h / (s + np.sqrt(t + h))
    mid = s + 0.5 * ds
    hm = 0.5 * ds * (mid + s)
    g1, f1 = g(x, prior, t)
    if cfg.rk == 1:
        y = retract(tdvp.channel(tn.add(x, g1, beta=2 * s * ds), h))
        last = f1
    else:
        y = retract(tdvp.channel(tn.add(x, g1, beta=s * ds), hm))
        g2, f2 = g(y, f1, mid * mid)
    if cfg.rk == 2:
        y = retract(
            tn.add(tdvp.channel(x, h), tdvp.channel(g2, h - hm), beta=2 * mid * ds)
        )
        last = f2
    elif cfg.rk == 4:
        y = retract(tn.add(tdvp.channel(x, hm), g2, beta=mid * ds))
        g3, f3 = g(y, f2, mid * mid)
        y = retract(
            tn.add(tdvp.channel(x, h), tdvp.channel(g3, h - hm), beta=2 * mid * ds)
        )
        g4, last = g(y, f3, t + h)
        z = tdvp.cut(tdvp.channel(tn.add(x, g1, beta=s * ds / 3), h), cfg.work)
        z = tdvp.cut(
            tn.add(z, tdvp.channel(g2, h - hm), beta=2 * mid * ds / 3), cfg.work
        )
        z = tdvp.cut(
            tn.add(z, tdvp.channel(g3, h - hm), beta=2 * mid * ds / 3), cfg.work
        )
        y = retract(tn.add(z, g4, beta=(s + ds) * ds / 3))
    correction = {}
    if cfg.balance:
        y, correction = balanced(y, cfg.cap)
    return (
        y,
        last,
        dict(
            kind="tdvp",
            t=t + h,
            h=h,
            stages=stages,
            balance=correction,
            bond=y.bond_dimension(),
        ),
    )


def trajectory(cfg):
    """Stream (t, stored X, receipt); independent checks can inspect each accepted root."""
    x = initial(cfg)
    yield 0.0, x, dict(kind="vacuum", t=0.0, bond=1)
    elapsed = 0.0
    start = perf_counter()
    x, _, r = opening(cfg)
    elapsed += perf_counter() - start
    t = r["t"]
    yield t, x, dict(r, evolution_seconds=elapsed)
    yield from advance(x, t, cfg, elapsed=elapsed)


def advance(x, t, cfg, prior=None, elapsed=0.0):
    """Continue a stored numerical root. A missing Krylov warm start is reset to zero."""
    if not 0 < t <= cfg.target or x.n != cfg.n:
        raise ValueError("invalid numerical restart")
    for stop in sorted({cfg.target, *(z for z in OBS if t < z <= cfg.target)}):
        while t < stop - 1e-15:
            if elapsed >= cfg.budget:
                raise TimeoutError("S120 evolution wall budget")
            start = perf_counter()
            h = min(0.16 * cfg.mesh, (np.sqrt(t) + 0.034 * cfg.mesh) ** 2 - t)
            if t < 0.125:
                h = min(h, t * cfg.relative * (2 + cfg.relative))
            if cfg.plateau and t >= 1:
                h = max(h, plateau_step(x))
            h = min(h, stop - t)
            x, prior, r = step(x, t, h, cfg, prior)
            t = stop if h == stop - t else t + h
            elapsed += perf_counter() - start
            yield t, x, dict(r, t=t, evolution_seconds=elapsed)
