"""Physical S-II-P on the S120 interval with extra jumps sqrt(gamma) X_j.

All model-dependent stages use the modified physical generator, including the
initial positive opening, the projected source, and the Lawson integrating factor.
"""

from dataclasses import dataclass
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn, mpo
from cp_accuracy_refinement import hermitian_round
from ..coherent_long_time import tdvp
from ..coherent_long_time.spin import physical_basis
from ..optimized_comparison.spin_balance import balanced
from ..optimized_comparison.spin_evolution import OBS, plateau_step
from ..scalable_siip.spin import Config as BaseConfig, metric, initial
from ..scalable_siip.spin_krylov import regularized_arnoldi
from ..scalable_siip.spin_predict import excitation_prior
from ..scalable_siip.spin_open import single_block, power, split
from ..spcg_galerkin_scaling.projected_solver import Problem


@dataclass(frozen=True)
class Config(BaseConfig):
    gamma: float = 1.0
    metric: str = "counter"
    full_audit: bool = False
    orient: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite(self.gamma) or self.gamma < 0 or self.solver != "arnoldi":
            raise ValueError("expected nonnegative onsite rate and projected Arnoldi")


def channel(x, h, gamma):
    """Apply the commuting bond/endpoint channel and the extra onsite channel."""
    if gamma < 0 or not np.isfinite(gamma):
        raise ValueError("invalid onsite gain")
    y = tdvp.channel(x, h)
    if gamma:
        multiplier = np.exp(-0.5 * gamma * h * tdvp.DIFFERENCE**2)[None, :, None]
        y.tensors = [a * multiplier for a in y.tensors]
    return y


def generator(x, gamma):
    """Three-rail Schur MPO of the physical generator."""
    w = np.zeros((3, 4, 3))
    w[0, :, 0] = w[2, :, 2] = 1.0
    w[0, :, 1] = tdvp.DIFFERENCE
    w[1, :, 2] = -tdvp.DIFFERENCE
    w[0, :, 2] = -(1.0 + 0.5 * gamma) * tdvp.DIFFERENCE**2
    return tdvp.apply_diagonal(x, [w[:1], *([w] * (x.n - 2)), w[:, :, 2:]])


def local_channel(width, h, gamma):
    """Reduced physical channel on the polarized product, including both edge noises."""
    bits = np.arange(1 << width)[:, None] >> np.arange(width - 1, -1, -1) & 1
    d = 2 * (bits[:, None, :] - bits[None, :, :])
    rate = (
        d[..., 0] ** 2
        + d[..., -1] ** 2
        + gamma * np.sum(d**2, axis=-1)
        + np.sum((d[..., 1:] + d[..., :-1]) ** 2, axis=-1)
    ) / 2
    return np.exp(-h * rate) / (1 << width)


def conditional_factor(n, h, width, factor_cap, gamma, cutoff=1e-15):
    """Sweep once, appending local conditional fourth-root factors from left to right."""
    if n < 2 or width not in (1, 2, 3, 4, 5) or factor_cap < 1 or h <= 0:
        raise ValueError("invalid physical opening geometry")
    width = min(n, width)
    r = power(local_channel(width, h, gamma), 0.25, cutoff)
    factor = split(tn.to_interleaved(r, width).reshape(1, -1), width, factor_cap)
    if width == 1:
        factor *= n
    else:
        inv = power(local_channel(width - 1, h, gamma), -0.25, cutoff)
        cond = np.kron(inv, np.eye(2)) @ r
        d = 1 << width
        to_matrix = (
            [0] + list(range(1, 2 * width + 1, 2)) + list(range(2, 2 * width + 1, 2))
        )
        from_matrix = np.argsort(to_matrix)
        unit = np.eye(2).ravel()
        for _ in range(width, n):
            trailing = factor[-width + 1 :]
            block = trailing[0]
            for a in trailing[1:]:
                block = np.tensordot(block, a, axes=([-1], [0]))
            dl = len(block)
            block = (block * unit).reshape([dl] + [2] * (2 * width))
            block = block.transpose(to_matrix).reshape(dl, d, d) @ cond
            block = block.reshape([dl] + [2] * (2 * width)).transpose(from_matrix)
            factor[-width + 1 :] = split(block, width, factor_cap)
    out = tn.MPS(n, max_bond=factor_cap)
    out.tensors = factor
    out.center = n - 1
    return out


def single_correct(factor, h, cap, gamma):
    """Restore the physical one-flip opening at small times by a factor congruence."""
    raw = tdvp.multiply(factor, mpo.adjoint(factor))
    block = single_block(raw) / tn.norm(raw)
    # P rho P is taken from the finite channel on the initial vacuum. This
    # subspace approximation retains the leading square-root opening and
    # neglects couplings to higher odd excitation sectors.
    target = single_block(channel(tdvp.initial(factor.n), h, gamma))
    update = power(target, 0.25, 1e-14) @ power(block, -0.5, 1e-14) - np.eye(factor.n)
    u, s, vh = np.linalg.svd(update, full_matrices=False)
    change = None
    for k, value in enumerate(s):
        if value <= 1e-12:
            break
        term = tn.dyad(value * u[:, k], vh[k])
        change = term if change is None else tdvp.cut(tn.add(change, term), cap)
    if change is None:
        return factor
    change.tensors = list(physical_basis(change.tensors))
    return tdvp.cut(tn.add(factor, tdvp.multiply(change, factor)), cap)


def opening(cfg, h=None):
    """Return the stored opening and the normalized Gram witness for its sign."""
    n, cap, width, factor_cap, single = (
        cfg.n,
        cfg.cap,
        cfg.window,
        cfg.factor_cap,
        cfg.single,
    )
    h = min(cfg.opening, cfg.target) if h is None else h
    a = conditional_factor(n, h, width, factor_cap, cfg.gamma)
    if single and n > width:
        a = single_correct(a, h, factor_cap, cfg.gamma)
    gram = tdvp.multiply(a, mpo.adjoint(a))
    length = tn.norm(gram)
    if length == 0:
        raise ArithmeticError("empty opening factor")
    gram = tn.scale(gram, 1 / length)
    x = hermitian_round(gram, cap, normalize=True)
    return (
        x,
        tn.scale(a, 1 / np.sqrt(length)),
        dict(
            kind="opening",
            t=h,
            h=h,
            window=min(width, n),
            local_dimension=2 ** min(width, n),
            single_correction=single and n > width,
            factor_bond=a.bond_dimension(),
            gram_bond=gram.bond_dimension(),
            bond=x.bond_dimension(),
            negative_upper=tn.distance(x, gram),
        ),
    )


def velocity(x, cfg, prior=None, t=None):
    """Approximate argmin ||Kv-b||²+mu²||v||² in native physical-site coordinates."""
    sq = tdvp.multiply(x, x)
    source = generator(sq, cfg.gamma)
    prob = Problem(x, x, "none", 1e-12)
    b = prob.space.encode(source)
    d = len(b)
    # Transform the scalar scale with physical volume without materializing the identity.
    mu = np.exp2(-0.5 * cfg.n) * cfg.damping

    pre = metric(prob, cfg.metric)
    analytic = bool(t is not None and 0 < t <= cfg.excitation_until)
    if analytic:
        base = prob.space.encode(excitation_prior(x, t, cfg.work))
    else:
        base = (
            prob.space.encode(prior) if cfg.warm and prior is not None else np.zeros(d)
        )
    v, calls = regularized_arnoldi(
        prob.apply, pre, b, base, mu, cfg.iterations, cfg.rtol, cfg.adaptive_krylov
    )
    info = 0 if calls < cfg.iterations else cfg.iterations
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
        iterations=calls,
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

    def propagate(state, delta):
        return channel(state, delta, cfg.gamma)

    def g(y, warm, clock):
        f, r = velocity(y, cfg, warm, clock)
        stages.append(r)
        return tn.add(f, generator(y, cfg.gamma), beta=-1), f

    def retract(y):
        return hermitian_round(y, cfg.cap, normalize=True)

    s = np.sqrt(t)
    ds = h / (s + np.sqrt(t + h))
    mid = s + 0.5 * ds
    hm = 0.5 * ds * (mid + s)
    g1, f1 = g(x, prior, t)
    if cfg.rk == 1:
        y = retract(propagate(tn.add(x, g1, beta=2 * s * ds), h))
        last = f1
    else:
        y = retract(propagate(tn.add(x, g1, beta=s * ds), hm))
        g2, f2 = g(y, f1, mid * mid)
    if cfg.rk == 2:
        y = retract(tn.add(propagate(x, h), propagate(g2, h - hm), beta=2 * mid * ds))
        last = f2
    elif cfg.rk == 4:
        y = retract(tn.add(propagate(x, hm), g2, beta=mid * ds))
        g3, f3 = g(y, f2, mid * mid)
        y = retract(tn.add(propagate(x, h), propagate(g3, h - hm), beta=2 * mid * ds))
        g4, last = g(y, f3, t + h)
        z = tdvp.cut(propagate(tn.add(x, g1, beta=s * ds / 3), h), cfg.work)
        z = tdvp.cut(tn.add(z, propagate(g2, h - hm), beta=2 * mid * ds / 3), cfg.work)
        z = tdvp.cut(tn.add(z, propagate(g3, h - hm), beta=2 * mid * ds / 3), cfg.work)
        y = retract(tn.add(z, g4, beta=(s + ds) * ds / 3))
    correction = {}
    if cfg.orient:
        # A nonzero positive canonical root has positive trace. This tests
        # only the global sign, not individual eigenvalue signs.
        trace = np.ones(1)
        for a in y.tensors:
            trace = trace @ ((a[:, 0, :] + a[:, 3, :]) / np.sqrt(2))
        correction["orientation_flipped"] = bool(trace[0].real < 0)
        if correction["orientation_flipped"]:
            y = tn.scale(y, -1.0)
            last = tn.scale(last, -1.0)
    if cfg.balance:
        y, update = balanced(y, cfg.cap)
        correction.update(update)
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
