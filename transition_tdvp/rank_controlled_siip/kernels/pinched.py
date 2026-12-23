"""Positive pinched block metric for real symmetric MINRES, offline trial."""

from time import perf_counter

import numpy as np

from ...compact_siip.sweep_solve import Pinch


def solve(action, b, config, *, apply=None, floor=0.05):
    """Run Lanczos on M^(1/2) K M^(1/2), in untransformed residual coordinates.

    M is the positive approximate inverse, projected after pinching and flooring.
    The floor modifies only M. Check the actual residual, including on breakdown.
    A null component of the solution may differ from unpreconditioned MINRES.
    """
    if config.damping or np.iscomplexobj(b):
        raise ValueError("real unshifted systems only")
    if b.shape != (action.f.dimension,) or not np.isfinite(b).all():
        raise ValueError("invalid source")
    t = perf_counter()
    pc = Pinch(action, floor)
    lower = min(float(f.min()) for f in pc.factors)
    if not np.isfinite(lower) or lower <= 0:
        raise ArithmeticError("invalid preconditioner")
    bytes_pc = sum(q.nbytes for q in (pc.q, pc.qh, pc.rt, pc.lt, *pc.factors))
    setup_s = perf_counter() - t
    pc_s = 0.0
    calls = inverses = 0
    A = apply if apply is not None else action

    def inverse(r):
        nonlocal pc_s, inverses
        start = perf_counter()
        z = pc(r)
        pc_s += perf_counter() - start
        inverses += 1
        d = float(r @ z)
        if not np.isfinite(d) or d < 0:
            raise ArithmeticError("invalid metric product")
        return z, np.sqrt(d)

    def matvec(v):
        nonlocal calls
        calls += 1
        return A(v)

    x = np.zeros_like(b)
    scale = np.linalg.norm(b)
    target = config.rtol * scale
    it = 0
    negative = False
    z, beta = inverse(b)
    phi = beta
    v = b.copy()
    prev = np.zeros_like(v)
    d = np.zeros_like(v)
    prev_d = np.zeros_like(v)
    beta_prev = eps = bar = s = 0.0
    c = -1.0
    while it < config.iterations and beta > 0:
        # In these coordinates the Lanczos vectors v and z represent one
        # normalized vector in the transformed space, with v.T @ z = 1.
        v /= beta
        z /= beta
        direction = z
        w = matvec(z) - beta_prev * prev
        alpha = float(z @ w)
        negative |= alpha < -np.finfo(float).eps * np.linalg.norm(w) * np.linalg.norm(z)
        w -= alpha * v
        z, beta = inverse(w)
        old_eps = eps
        delta = c * bar + s * alpha
        gbar = s * bar - c * alpha
        eps = s * beta
        bar = -c * beta
        gamma = np.hypot(gbar, beta)
        it += 1
        if gamma <= np.finfo(float).eps * max(abs(alpha), beta_prev, abs(delta), abs(old_eps)):
            break
        c, s = gbar / gamma, beta / gamma
        prev_d, d = d, (direction - old_eps * prev_d - delta * d) / gamma
        x += c * phi * d
        phi *= s
        # ||r|| <= ||sqrt(M)r|| / sqrt(lower)
        if abs(phi) <= np.sqrt(lower) * target:
            break
        prev, v, beta_prev = v, w, beta
    residual = np.linalg.norm(matvec(x) - b)
    if not np.isfinite(residual):
        raise ArithmeticError("nonfinite residual")
    return x, dict(
        iterations=it,
        matvecs=calls,
        source_norm=scale,
        initial_residual=scale,
        negative_curvature=bool(negative),
        solver="pinched_minres",
        relative_residual=residual / (scale or 1.0),
        residual=residual,
        converged=bool(residual <= target),
        pc_s=pc_s,
        pc_setup_s=setup_s,
        pc_bytes=bytes_pc,
        inverses=inverses,
    )
