"""Relative, right-preconditioned Krylov solve of the projected Sylvester equation."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SolverConfig:
    iterations: int = 24
    rtol: float = 1e-5
    damping: float = 0.0
    restart: int = 24

    def __post_init__(self):
        if (
            self.iterations < 1
            or self.restart < 1
            or not 0 < self.rtol < 1
            or not np.isfinite(self.damping)
            or self.damping < 0
        ):
            raise ValueError("invalid projected-solver budgets")


def solve(apply, b, initial=None, precondition=None, config=None):
    """Solve Kv=b in Krylov space without requiring positive curvature.

    Damping is relative to the matrix norm measured on each small search space.
    Its penalty applies to the correction. Restarting or a supplied initial
    guess may retain a null component. Residuals refer to the original K.
    """
    c = config or SolverConfig()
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
        raise ValueError("finite one-dimensional projected input required")
    normb = np.linalg.norm(b)
    calls = 0

    def action(v):
        nonlocal calls
        calls += 1
        y = np.asarray(apply(v), dtype=float)
        if y.shape != b.shape or not np.isfinite(y).all():
            raise ArithmeticError("invalid projected operator action")
        return y

    r = b - action(x) if np.any(x) else b.copy()
    initial_residual = np.linalg.norm(r)
    denominator = normb if normb > 0 else max(initial_residual, np.finfo(float).tiny)
    negative = False
    directions_used = 0
    while directions_used < c.iterations and np.linalg.norm(r) > c.rtol * denominator:
        base = x.copy()
        beta = np.linalg.norm(r)
        q = [r / beta]
        z = []
        size = min(c.restart, c.iterations - directions_used, len(b))
        h = np.zeros((size + 1, size))
        best = np.linalg.norm(r)
        improved = False
        for j in range(size):
            direction = (
                q[j] if precondition is None else np.asarray(precondition(q[j]), float)
            )
            length = np.linalg.norm(direction)
            if not np.isfinite(length) or length == 0:
                break
            direction = direction / length
            z.append(direction)
            w = action(direction)
            negative = negative or float(direction @ w) < -1e-12 * np.linalg.norm(w)
            original = np.linalg.norm(w)
            for _ in range(2):
                for k, u in enumerate(q):
                    coef = float(u @ w)
                    h[k, j] += coef
                    w -= coef * u
            h[j + 1, j] = np.linalg.norm(w)
            small = h[: j + 2, : j + 1]
            rhs = np.zeros(j + 2)
            rhs[0] = beta
            if c.damping:
                # Euclidean correction norm, even under a variable metric.
                _, rz = np.linalg.qr(np.column_stack(z), mode="reduced")
                system = np.vstack((small, c.damping * np.linalg.norm(small, 2) * rz))
                target = np.r_[rhs, np.zeros(rz.shape[0])]
            else:
                system, target = small, rhs
            y = np.linalg.lstsq(system, target, rcond=1e-13)[0]
            residual = np.linalg.norm(rhs - small @ y)
            directions_used += 1
            if residual < best:
                best = residual
                x = base + np.column_stack(z) @ y
                improved = True
            if residual <= c.rtol * denominator or h[j + 1, j] <= 2e-14 * max(
                original, np.finfo(float).tiny
            ):
                break
            q.append(w / h[j + 1, j])
        r = b - action(x)
        if not improved:
            break
    return x, dict(
        iterations=directions_used,
        matvecs=calls,
        relative_residual=float(np.linalg.norm(r) / denominator),
        residual=float(np.linalg.norm(r)),
        initial_residual=float(initial_residual),
        source_norm=float(normb),
        negative_curvature=bool(negative),
        converged=bool(np.linalg.norm(r) <= c.rtol * denominator),
    )
