"""Matrix-free MINRES on an orthonormal real Hermitian tangent frame."""

import numpy as np
from ..unified_siip.solver import SolverConfig


def _norm(value):
    # Preserve ordinary rounding for well-scaled input, with a scaled fallback
    # when the sum of squares underflows or overflows.
    size = float(np.linalg.norm(value))
    if size == 0 or not np.isfinite(size):
        peak = float(np.max(np.abs(value), initial=0.0))
        if peak and np.isfinite(peak):
            size = peak * float(np.linalg.norm(value / peak))
    if not np.isfinite(size):
        raise ArithmeticError("projected norm exceeds numerical range")
    return size


def solve(apply, b, initial=None, precondition=None, config=None):
    """Minimize ||b - A x|| with short Lanczos and Givens recurrences.

    A is the symmetric tangent compression of the anticommutator. The
    equation may be singular or indefinite after compression of the root.
    Stop against the source norm, then measure the actual residual. The
    iteration cap provides a regularization option near a rank opening.
    """
    cfg = config or SolverConfig()
    if precondition is not None or cfg.damping:
        raise ValueError(
            "unpreconditioned MINRES requires identity metric and zero damping"
        )
    if np.iscomplexobj(b) or np.iscomplexobj(initial):
        raise ValueError("real Hermitian coordinates required")
    b = np.asarray(b, dtype=float)
    x = (
        np.zeros_like(b)
        if initial is None
        else np.array(initial, dtype=float, copy=True)
    )
    if (
        b.ndim != 1
        or x.shape != b.shape
        or not np.isfinite(b).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("finite real coordinate vectors required")
    calls = 0

    def action(v):
        nonlocal calls
        calls += 1
        y = np.asarray(apply(v))
        if np.iscomplexobj(y):
            raise ArithmeticError("projected operator must return real coordinates")
        y = np.asarray(y, dtype=float)
        if y.shape != b.shape or not np.isfinite(y).all():
            raise ArithmeticError("invalid projected operator action")
        return y

    source = _norm(b)
    r = b - action(x) if np.any(x) else b.copy()
    initial_residual = residual = _norm(r)
    scale = source or initial_residual or 1.0
    iterations = 0
    negative = False
    while residual > cfg.rtol * scale and iterations < cfg.iterations:
        beta = residual
        v = r / beta
        previous_v = np.zeros_like(v)
        direction = np.zeros_like(v)
        previous_direction = np.zeros_like(v)
        previous_beta = dbar = epsilon = 0.0
        cosine, sine, phi_bar = -1.0, 0.0, beta
        before = residual
        while iterations < cfg.iterations:
            w = action(v) - previous_beta * previous_v
            alpha = float(v @ w)
            negative |= alpha < -np.finfo(float).eps * np.linalg.norm(w)
            w -= alpha * v
            beta = _norm(w)
            old_epsilon = epsilon
            delta = cosine * dbar + sine * alpha
            gbar = sine * dbar - cosine * alpha
            epsilon = sine * beta
            dbar = -cosine * beta
            gamma = np.hypot(gbar, beta)
            iterations += 1
            if gamma <= np.finfo(float).eps * max(
                abs(alpha), previous_beta, abs(delta), abs(old_epsilon)
            ):
                break
            cosine, sine = gbar / gamma, beta / gamma
            previous_direction, direction = (
                direction,
                (v - old_epsilon * previous_direction - delta * direction) / gamma,
            )
            x += (cosine * phi_bar) * direction
            phi_bar *= sine
            if abs(phi_bar) <= cfg.rtol * scale or beta == 0.0:
                break
            previous_v, v, previous_beta = v, w / beta, beta
        r = b - action(x)
        residual = _norm(r)
        if not np.isfinite(residual):
            raise ArithmeticError("nonfinite MINRES residual")
        if residual >= before:
            break
    return x, dict(
        iterations=iterations,
        matvecs=calls,
        residual=residual,
        relative_residual=residual / scale,
        initial_residual=initial_residual,
        source_norm=source,
        negative_curvature=bool(negative),
        converged=residual <= cfg.rtol * scale,
        solver="minres",
    )
