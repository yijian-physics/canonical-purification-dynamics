"""Bounded corrections to a current-root physical pump force predictor.

The predictor remains a tangent vector derived from the current numerical X.
A short range-filtered search avoids spending the correction budget on almost
invisible Sylvester directions. Neither a reference root nor physical time is
an input to this solve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Correction:
    iterations: int = 3
    rtol: float = 1e-4
    trust: float | None = 0.15
    range_start: bool = True
    damping: float = 0.0

    def __post_init__(self):
        if (
            not isinstance(self.iterations, (int, np.integer))
            or self.iterations < 0
            or not 0 < self.rtol < 1
        ):
            raise ValueError("invalid force correction budget")
        if self.trust is not None and (not np.isfinite(self.trust) or self.trust <= 0):
            raise ValueError("trust ratio must be positive or None")
        if not np.isfinite(self.damping) or self.damping < 0:
            raise ValueError("relative damping must be nonnegative")


def _small_step(images, residual, radius, damping):
    """Euclidean least-squares correction on an orthonormal search space."""
    matrix = np.column_stack(images)
    u, sigma, vh = np.linalg.svd(matrix, full_matrices=False)
    scale = sigma[0] if len(sigma) else 0.0
    if scale == 0:
        return np.zeros(len(images)), False
    # Scale the tiny least-squares equation before forming squared singular values.
    vals = sigma / scale
    weights = vals * ((u.T @ residual) / scale)

    def candidate(lam):
        denom = vals**2 + damping**2 + lam
        return vh.T @ np.divide(
            weights, denom, out=np.zeros_like(weights), where=denom > 0
        )

    out = candidate(0.0)
    if radius is None or np.linalg.norm(out) <= radius:
        return out, False
    low, high = 0.0, max(np.linalg.norm(weights) / radius, np.finfo(float).tiny)
    for _ in range(48):
        middle = (low + high) / 2
        if np.linalg.norm(candidate(middle)) > radius:
            low = middle
        else:
            high = middle
    return candidate(high), True


def refine(apply, b, initial, config=None):
    """Minimize the projected Sylvester residual in a bounded Krylov correction.

    `range_start=True` uses span(Kr, K²r, ...) for r=b-K initial. Ordinary
    residual-start search is the explicit ablation. The norm ball is relative
    to the predictor; no bound is applied to a zero predictor. Damping is
    relative to the singular scale measured in the small search space.
    """
    c = config or Correction()
    b, seed = np.asarray(b, float), np.asarray(initial, float)
    if (
        b.ndim != 1
        or seed.shape != b.shape
        or not np.isfinite(b).all()
        or not np.isfinite(seed).all()
    ):
        raise ValueError("finite equally shaped projected vectors are required")
    calls = 0

    def action(v):
        nonlocal calls
        calls += 1
        out = np.asarray(apply(v), float)
        if out.shape != b.shape or not np.isfinite(out).all():
            raise ArithmeticError("nonfinite projected action")
        return out

    residual = b - action(seed) if np.any(seed) else b.copy()
    base_error = np.linalg.norm(residual)
    normb = np.linalg.norm(b)
    denominator = normb if normb > 0 else max(base_error, np.finfo(float).tiny)
    seednorm = np.linalg.norm(seed)
    radius = c.trust * seednorm if c.trust is not None and seednorm > 0 else None
    best, out = base_error, seed.copy()
    directions, images = [], []
    limited, negative = False, False
    if c.iterations and base_error > c.rtol * denominator:
        # Normalize before the first K multiplication: the physical scale of b
        # must not be squared and underflow in a range-filtered start.
        w = action(residual / base_error) if c.range_start else residual / base_error
        for _ in range(min(c.iterations, len(b))):
            original = np.linalg.norm(w)
            for _pass in range(2):
                for q in directions:
                    w -= (w @ q) * q
            length = np.linalg.norm(w)
            if length <= 2e-14 * max(original, np.finfo(float).tiny):
                break
            q = w / length
            directions.append(q)
            w = action(q)
            negative = negative or q @ w < -1e-12 * np.linalg.norm(w)
            images.append(w.copy())
            y, active = _small_step(images, residual, radius, c.damping)
            limited = limited or active
            error = np.linalg.norm(residual - np.column_stack(images) @ y)
            if error < best:
                best = error
                out = seed + np.column_stack(directions) @ y
            if best <= c.rtol * denominator:
                break
    error = np.linalg.norm(b - action(out)) if directions else base_error
    return out, {
        "iterations": len(directions),
        "matvecs": calls,
        "residual": float(error),
        "relative_residual": float(error / denominator),
        "initial_residual": float(base_error),
        "initial_relative": float(base_error / denominator),
        "source_norm": float(normb),
        "correction_norm": float(np.linalg.norm(out - seed)),
        "correction_ratio": float(np.linalg.norm(out - seed) / seednorm)
        if seednorm
        else None,
        "trust_active": bool(limited),
        "negative_curvature": bool(negative),
        "converged": bool(error <= c.rtol * denominator),
        "range_start": c.range_start,
    }


def coefficient_gaussian(x, gamma, measured=False):
    """Canonical Gaussian pair lift from moments of the current numerical root.

    A pair rotation with symmetric coefficient K has Cdot=S K+K S. For the
    gain generator, Cdot=G-{G,C}/2. On the positive Gaussian manifold,
    S=sqrt(C(1-C)); using the measured cross moment instead matches covariance
    velocity also away from that manifold. C and S are freshly contracted from
    X and never propagated as independent states.

    At gamma=0 the known empty dark orbital is excluded. Material violations
    of covariance probabilities or measured-cross positivity raise rather
    than being silently clipped. A nonzero unresolved source signals that a
    finite pair velocity cannot represent the requested rank opening.
    """
    from ..vacuum_spatial_tdvp.pump_spatial import bright, gain, moments_sweep

    if not np.isfinite(gamma) or gamma < 0:
        raise ValueError("gain rate must be finite and nonnegative")
    covariance, cross = moments_sweep(x)
    covariance = (covariance + covariance.T) / 2
    cross = (cross + cross.T) / 2
    gram = gain(x.n) + gamma * np.eye(x.n)
    basis = bright(x.n) if gamma == 0 else np.eye(x.n)
    c = basis.T @ covariance @ basis
    g = basis.T @ gram @ basis
    eigen, modes = np.linalg.eigh(c)
    probability_defect = max(0.0, -float(eigen[0]), float(eigen[-1]) - 1.0)
    slack = max(1e-12, 128 * x.n * np.finfo(float).eps)
    if probability_defect > slack:
        raise ArithmeticError(
            "current-root covariance lies outside physical probabilities"
        )
    occupations = np.clip(eigen, 0.0, 1.0)
    holes = (modes * (1.0 - occupations)) @ modes.T
    source = (g @ holes + holes @ g) / 2
    if measured:
        metric = basis.T @ cross @ basis
        sigma, vectors = np.linalg.eigh((metric + metric.T) / 2)
        minimum = float(sigma[0])
        if minimum < -slack:
            raise ArithmeticError("measured cross moment has a negative branch defect")
        sigma = np.maximum(sigma, 0.0)
    else:
        sigma = np.sqrt(occupations * (1.0 - occupations))
        vectors = modes
        minimum = float(np.min(sigma))
    transformed = vectors.T @ source @ vectors
    denominator = sigma[:, None] + sigma[None, :]
    threshold = (
        128
        * x.n
        * np.finfo(float).eps
        * max(float(np.max(sigma)), np.finfo(float).tiny)
    )
    resolved = denominator > threshold
    unresolved = float(np.linalg.norm(np.where(resolved, 0.0, transformed)))
    source_slack = slack * max(
        float(np.linalg.norm(g)), float(np.linalg.norm(source)), 1e-300
    )
    if unresolved > source_slack:
        raise ArithmeticError("finite pair coefficient needs a separate rank opening")
    coefficient = np.divide(
        transformed, denominator, out=np.zeros_like(transformed), where=resolved
    )
    coefficient = vectors @ coefficient @ vectors.T
    coefficient = basis @ ((coefficient + coefficient.T) / 2) @ basis.T
    full_source = gram - (gram @ covariance + covariance @ gram) / 2
    actual_covariance_defect = np.linalg.norm(
        cross @ coefficient + coefficient @ cross - full_source
    )
    info = {
        "predictor_kind": "measured" if measured else "gaussian",
        "covariance_min": float(eigen[0]),
        "covariance_max": float(eigen[-1]),
        "covariance_clipping": probability_defect,
        "pair_metric_min": minimum,
        "pair_source_unresolved": unresolved,
        "pair_covariance_defect": float(actual_covariance_defect),
        "covariance_commutator": float(
            np.linalg.norm(gram @ covariance - covariance @ gram)
        ),
    }
    if gamma == 0:
        dark = (-1.0) ** np.arange(x.n) / np.sqrt(x.n)
        info.update(
            dark_population=float(dark @ covariance @ dark),
            dark_cross=float(np.linalg.norm(basis.T @ covariance @ dark)),
        )
    return coefficient, info


def coefficient_hybrid(x, gamma):
    """Signed legacy response plus the exact Gaussian noncommuting correction.

    The legacy term retains the measured cross moment, including its sign.
    The added term is K_gaussian(C)-K_legacy(C,sqrt(C(1-C))), evaluated without
    subtraction. It vanishes on the commuting manifold and is exact for a
    positive Gaussian root, but is only a closure away from that manifold.
    No covariance or cross moment is propagated independently of X.
    """
    from ..vacuum_spatial_tdvp.pump_spatial import bright, gain, moments_sweep

    if not np.isfinite(gamma) or gamma < 0:
        raise ValueError("gain rate must be finite and nonnegative")
    covariance, cross = moments_sweep(x)
    covariance = (covariance + covariance.T) / 2
    cross = (cross + cross.T) / 2
    gram = gain(x.n) + gamma * np.eye(x.n)
    basis = bright(x.n) if gamma == 0 else np.eye(x.n)
    c = basis.T @ covariance @ basis
    s = basis.T @ cross @ basis
    g = basis.T @ gram @ basis
    values, modes = np.linalg.eigh(c)
    slack = max(1e-12, 128 * x.n * np.finfo(float).eps)
    defect = max(0.0, -float(values[0]), float(values[-1]) - 1.0)
    if defect > slack:
        raise ArithmeticError(
            "current-root covariance lies outside physical probabilities"
        )
    occupation = np.clip(values, 0.0, 1.0)
    hole = 1 - occupation
    gm = modes.T @ g @ modes
    if np.any((occupation <= np.finfo(float).tiny) & (np.diag(gm) > slack)):
        raise ArithmeticError("finite pair coefficient needs a separate rank opening")
    total = occupation[:, None] + occupation[None, :]
    legacy_rhs = modes.T @ ((s @ g + g @ s) / 2) @ modes
    resolved = total > max(1e-15, 1e-13 * float(np.max(occupation)))
    legacy = np.divide(legacy_rhs, total, out=np.zeros_like(total), where=resolved)
    rootn, rootq = np.sqrt(occupation), np.sqrt(hole)
    sine_difference = rootn[:, None] * rootq[None, :] - rootq[:, None] * rootn[None, :]
    metric = rootn * rootq
    denominator = 2 * total * (metric[:, None] + metric[None, :])
    correction = np.divide(
        gm * sine_difference**2,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    coefficient = basis @ modes @ (legacy + correction) @ modes.T @ basis.T
    coefficient = (coefficient + coefficient.T) / 2
    source = gram - (gram @ covariance + covariance @ gram) / 2
    info = {
        "predictor_kind": "hybrid",
        "covariance_min": float(values[0]),
        "covariance_max": float(values[-1]),
        "covariance_clipping": defect,
        "pair_metric_min": float(np.linalg.eigvalsh(s)[0]),
        "pair_covariance_defect": float(
            np.linalg.norm(cross @ coefficient + coefficient @ cross - source)
        ),
        "covariance_commutator": float(
            np.linalg.norm(gram @ covariance - covariance @ gram)
        ),
        "pair_noncommuting_correction": float(np.linalg.norm(correction)),
        "pair_legacy_norm": float(np.linalg.norm(legacy)),
    }
    if gamma == 0:
        dark = (-1.0) ** np.arange(x.n) / np.sqrt(x.n)
        info.update(
            dark_population=float(dark @ covariance @ dark),
            dark_cross=float(np.linalg.norm(basis.T @ covariance @ dark)),
        )
    return coefficient, info
