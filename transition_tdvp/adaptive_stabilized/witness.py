"""Root-only Hermitian factor fitting and post-compression active guards."""
from functools import lru_cache
import numpy as np
from numpy.polynomial import chebyshev
from ..davidson import herm
from ..exact_solver_comparison.witness import _defect, _linear, _negative, _round, _trace_norm


@lru_cache(maxsize=4)
def _coefficients(degree):
    # Interpolate on the real unit interval after rescaling the Hermitian input.
    return chebyshev.chebinterpolate(lambda t: np.sqrt(np.maximum(t, 0)), degree)


def polynomial_seed(x, degree=32):
    """Matrix Clenshaw evaluation of sqrt(max(t,0)), corrected to vanish at zero.

    The Frobenius norm bounds the spectral radius without diagonalizing X.
    Products in this small-system implementation are dense.
    """
    radius = np.linalg.norm(x)
    if radius == 0:
        return np.zeros_like(x)
    a = x / radius
    ident = np.eye(len(x))
    coeff = _coefficients(degree)
    older = np.zeros_like(a)
    last = np.zeros_like(a)
    for c in coeff[:0:-1]:
        older, last = last, 2 * a @ last - older + c * ident
    value = a @ last - older + (coeff[0] - chebyshev.chebval(0., coeff)) * ident
    return np.sqrt(radius) * herm(value)


def _fit(raw, incoming, chi_h, retract, solver, rtol, maxiter, updates):
    h = incoming
    dist = _defect(raw, h)
    history, solves, lengths = [dist], [], []
    for _ in range(updates):
        if dist <= max(1e-12, rtol * np.linalg.norm(raw)):
            break
        rhs = herm(raw - h @ h.conj().T)
        if not np.any(h):
            # At H=0 the linearization vanishes and the active-rank tangent
            # frame is undefined. Continue with the finite polynomial restart.
            solves.append(dict(status="zero_coefficient", iterations=0,
                               residual_abs=float(np.linalg.norm(rhs)), projected_residual_abs=None))
            break
        inc, audit = _linear(h, rhs, chi_h, solver, rtol, maxiter)
        solves.append(dict(status=audit.get("status"), iterations=audit.get("iterations"),
                           residual_abs=float(np.linalg.norm(h @ inc + inc @ h - rhs)),
                           projected_residual_abs=audit.get("projected_residual_abs")))
        for length in (1., .5, .25, .125, .0625, .03125):
            trial = retract(h + length * inc, chi_h)
            next_dist = _defect(raw, trial)
            if next_dist < dist * (1. - 10 * np.finfo(float).eps):
                h, dist = trial, next_dist
                history.append(dist)
                lengths.append(length)
                break
        else:
            break
    return h, history, solves, lengths


def fit_guard(raw, h, chi_x, chi_h, *, tol, solver="davidson", mode="active",
              restart=True, policy="linked", retract=None, forbidden=None,
              maxiter=100, rtol=1e-7, updates=3):
    """Return candidate, factor and audit. Neither fit nor guard accepts a reference.

    The supplied retraction must return the *unnormalized* Hermitian matrix
    rounded to the total cap, on the supplied invariant support.
    """
    if min(chi_x, chi_h, maxiter) < 1 or tol <= 0 or updates < 0:
        raise ValueError("positive bonds, budget and local tolerance required")
    if mode not in ("off", "passive", "active") or policy not in ("legacy", "linked"):
        raise ValueError("unknown witness mode or guard policy")
    retract = _round if retract is None else retract
    n0 = _negative(raw)
    density_cap = .01 if policy == "legacy" else min(.01, 4 * tol)
    allowance = 1.e-12 if policy == "legacy" else max(1e-12, .1 * tol)
    info = dict(mode=mode, policy=policy, solver=solver, chi_x=chi_x, chi_h=chi_h,
                negative_before=n0, negative_after=n0, negativity_allowance=allowance,
                density_cap=density_cap, needs_retry=False, repair_accepted=False,
                nonlinear_stagnation=False, restart_accepted=False, restart_attempted=False,
                initial_distance=None, fitted_distance=None, witness_distance=None,
                linear_solves=[], step_lengths=[], iterations=0)
    if mode == "off":
        return raw, h, dict(info, repair_status="off")
    fitted, history, solves, lengths = _fit(raw, h, chi_h, retract, solver, rtol, maxiter, updates)
    dist = history[-1]
    # When Newton stalls near the cone floor (large negativity), a new seed may
    # change the factor gauge. Evaluate its actual post-cut cost before using it.
    stall = dist > max(1.e-10, rtol * np.linalg.norm(raw)) and (
        len(solves) > len(lengths) or (len(history) >= 2 and history[-1] >= .95 * history[-2]))
    info.update(initial_distance=history[0], fit_history=history, linear_solves=solves,
                step_lengths=lengths, nonlinear_stagnation=bool(stall))
    if restart and stall:
        seed = retract(polynomial_seed(raw), chi_h)
        initial = _defect(raw, seed)
        info.update(restart_attempted=True, polynomial_degree=32, restart_seed_distance=initial)
        # A competing restart has its own three-step budget. Discard if it
        # fails to improve the attained factor's actual post-truncation distance.
        other, record, calls, etas = _fit(raw, seed, chi_h, retract, solver, rtol, maxiter, updates)
        info.update(restart_history=record, restart_linear_solves=calls, restart_step_lengths=etas)
        if record[-1] < dist * (1 - 1.e-10):
            fitted, dist = other, record[-1]
            info["restart_accepted"] = True
    info.update(fitted_distance=dist, witness_distance=dist,
                iterations=sum(s.get("iterations") or 0 for s in solves+info.get("restart_linear_solves",[])))
    if mode == "passive" or n0 <= allowance:
        return raw, fitted, dict(info, repair_status="passive" if mode == "passive" else "within_negativity_allowance")
    product = herm(fitted @ fitted.conj().T)
    root = retract(product, chi_x)
    scale = np.linalg.norm(root)
    if scale < 1.e-14:
        return raw, fitted, dict(info, repair_status="zero_product", needs_retry=True)
    factor_scale = np.linalg.norm(product) if policy == "legacy" else scale
    root, factor = root / scale, fitted / np.sqrt(factor_scale)
    n_new, w_new = _negative(root), _defect(root, factor)
    shift = _trace_norm(root @ root - raw @ raw)
    before = 0. if forbidden is None else float(forbidden(raw))
    after = 0. if forbidden is None else float(forbidden(root))
    guards = dict(negative_decreases=n_new < n0 - 1.e-12, witness_decreases=w_new < dist-1.e-12,
                  density_displacement=shift <= density_cap, sector=after <= before+1.e-12)
    accepted = all(guards.values())
    info.update(repair_accepted=accepted, safeguards=guards, repair_density_trace_change=shift,
                proposed_root_change=float(np.linalg.norm(root-raw)), proposed_negative_norm=n_new,
                raw_product_negative=_negative(product), compressed_product_negative=_negative(root*scale),
                norm_before_normalization=float(scale), proposed_witness_distance=w_new,
                sector_before=before, sector_proposed=after,
                repair_status="accepted" if accepted else "guard_rejected")
    if accepted:
        info.update(negative_after=n_new, witness_distance=w_new, needs_retry=n_new > allowance)
        return root, factor, info
    return raw, fitted, dict(info, needs_retry=True)
