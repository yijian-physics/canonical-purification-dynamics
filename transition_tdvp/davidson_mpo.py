"""Ambient Davidson force refinement using only spin MPOs.

The diagonal of the Sylvester map in the matrix-unit basis is the action
V -> D V + V D with D=diag(X). A short Richardson polynomial approximates
its inverse using diagonal MPO products. It changes only the search direction.
The least-residual solve, original-equation audit and endpoint checks use X.
"""
from __future__ import annotations

import numpy as np

from factor_tdvp.tangent_solver import mpo, tn
from cp_accuracy_refinement import hermitian_round
from .projected import _check_hermitian, _product


def _sum(terms):
    result = tn.scale(terms[0][1], terms[0][0])
    for weight, value in terms[1:]:
        result = tn.add(result, value, beta=weight)
    return result


def _action(x, v):
    left = _product(x, v)
    return tn.add(left, mpo.adjoint(left))


def _least_residual(images, target):
    """Lossless common prefix QR leaves a small rectangular LS system.

    At each site all vector images, plus the target, share a prefix isometry.
    The final right bonds are scalar, so each state occupies a single column.
    This retains singular values instead of squaring them in a Gram matrix.
    """
    states = [*images, target]
    carries = [np.ones((1, 1)) for _ in states]
    for j in range(target.n):
        right = [state.tensors[j].shape[-1] for state in states]
        blocks = [np.tensordot(c, state.tensors[j], axes=(1, 0)).reshape(-1, r)
                  for c, state, r in zip(carries, states, right)]
        panel = np.concatenate(blocks, axis=1)
        if j < target.n - 1:
            reduced = np.linalg.qr(panel, mode="r")
            carries = np.split(reduced, np.cumsum(right)[:-1], axis=1)
    real_panel = np.vstack((panel.real, panel.imag))
    return np.linalg.lstsq(real_panel[:, :-1], real_panel[:, -1], rcond=None)[0]


def _jacobi_polynomial(x, work_bond, degree):
    diagonal = tn.scale(x, 1.)
    for core in diagonal.tensors:
        core[:, 1:3, :] = 0.
    # A triangle bound for the largest absolute diagonal entry. The backwards
    # recurrence allows the local bit to differ for each left virtual index,
    # giving an upper bound. Frobenius norm gives a second independent bound.
    upper = np.ones(1)
    for core in reversed(diagonal.tensors):
        upper = np.maximum(abs(core[:, 0]) @ upper, abs(core[:, 3]) @ upper)
    scale = 2 * min(float(upper[0]), tn.norm(diagonal))

    def apply(residual):
        direction = residual
        if scale > np.finfo(float).tiny:
            for _ in range(degree - 1):
                direction = hermitian_round(_sum([(1., residual), (1., direction),
                                                   (-1./scale, _action(diagonal, direction))]),
                                            work_bond)
        # The common scalar 1/scale drops out on normalizing the direction.
        return direction

    return apply, scale


def davidson_force_mpo(x, rhs, *, work_bond=16, rtol=1e-7, atol=1e-12,
                       maxiter=60, space=8, precondition=True, degree=4,
                       range_preserving=False):
    """Solve X F+F X=rhs over a restarted space of ambient MPO directions.

    work_bond caps the stored search vectors and trial force. Operator images
    and the accepted-force residual are never bond-truncated; local products
    and a QR panel can therefore exceed work_bond. At singular X a supplied
    null-space forcing stays visible in the full residual. Plain Jacobi may
    mix kernel and range. range_preserving applies S_X p(J)^2 to residuals,
    which lies in the Sylvester range before rounding, without a projector.
    """
    if x.n != rhs.n or not 0 < rtol < 1 or not np.isfinite(atol) or atol < 0:
        raise ValueError("Invalid chain lengths or accuracy parameters")
    if any(int(i) != i or i < 1 for i in (work_bond, maxiter, space, degree)):
        raise ValueError("Bond, iteration, restart, and polynomial counts must be positive integers")
    if range_preserving and not precondition:
        raise ValueError("range_preserving selects a Jacobi preconditioner")
    xnorm, rhs_norm = _check_hermitian(x), _check_hermitian(rhs)
    pre, scale = (_jacobi_polynomial(x, work_bond, degree) if precondition
                  else (lambda r: r, None))
    fit = tn.scale(x, 0.)
    best, best_norm = fit, rhs_norm
    offset, anchor, residual = fit, rhs, rhs
    directions, images, history = [], [], []
    threshold = max(atol, rtol * rhs_norm)
    status = "iteration_limit"
    for _ in range(maxiter):
        if best_norm <= threshold:
            break
        direction = pre(residual)
        if range_preserving:
            direction = _action(x, pre(direction))
        direction = hermitian_round(direction, work_bond)
        original = tn.norm(direction)
        # Truncation can reintroduce old directions. Measure and remove their
        # overlap again before adding the new vector to the small LS problem.
        if directions:
            for _ in range(2):
                terms = [(1., direction)] + [(-tn.overlap(q, direction).real, q)
                                             for q in directions]
                direction = hermitian_round(_sum(terms), work_bond)
        norm = tn.norm(direction)
        if norm <= max(np.finfo(float).tiny, 1e-12 * original):
            status = "stagnated"
            break
        direction = tn.scale(direction, 1 / norm)
        directions.append(direction)
        images.append(_action(x, direction))
        weights = _least_residual(images, anchor)
        fit = hermitian_round(_sum([(1., offset), *zip(weights, directions)]), work_bond)
        residual = tn.add(rhs, _action(x, fit), beta=-1.)
        actual = tn.norm(residual)
        history.append(actual)
        if actual < best_norm:
            best, best_norm = fit, actual
        if len(directions) == space:
            offset = best
            residual = anchor = tn.add(rhs, _action(x, best), beta=-1.)
            directions.clear()
            images.clear()
    residual = tn.add(rhs, _action(x, best), beta=-1.)
    normal = tn.norm(_action(x, residual))
    if best_norm <= threshold:
        status = "converged"
    elif normal <= max(atol, rtol * rhs_norm) * (2 * xnorm):
        status = "stationary_unresolved"
    return best, dict(status=status, iterations=len(history), residual_abs=best_norm,
                      full_residual=best_norm / rhs_norm if rhs_norm else best_norm,
                      normal_residual_abs=normal, jacobi_scale=scale, history=history,
                      work_bond=work_bond, degree=degree if precondition else 0, preconditioned=bool(precondition),
                      range_preserving=range_preserving)


def davidson_step_mpo(x, rhs_mpo, dt, chi, *, before_stage=None, **solver):
    """Smooth midpoint step using two iteratively refined force linear solves."""
    if not np.isfinite(dt) or dt <= 0 or int(chi) != chi or chi < 1:
        raise ValueError("Invalid step size or state bond")
    solves = []

    def velocity(elapsed, stage):
        if before_stage is not None:
            before_stage(elapsed, stage)
        square = _product(stage, stage)
        square = tn.compress(square, square.bond_dimension())[0]
        rhs = rhs_mpo(square)
        rhs = tn.compress(rhs, rhs.bond_dimension())[0]
        f, info = davidson_force_mpo(stage, rhs, **solver)
        solves.append(info)
        return f, info

    def retract(value):
        return hermitian_round(value, chi, normalize=True), {}

    current, _ = tn.midpoint_step(x, 0., dt, velocity, chi, retract=retract, mode="two")
    return current, dict(solves=solves)


def davidson_witness_mpo(x, h, chi, *, updates=4, **solver):
    """Fit H using ambient Davidson corrections with X held fixed."""
    if int(updates) != updates or updates < 0 or int(chi) != chi or chi < 1 or x.n != h.n:
        raise ValueError("Invalid witness update count, bond or chain length")
    size = _check_hermitian(x)
    _check_hermitian(h)
    h = hermitian_round(h, chi)
    residual = tn.add(x, _product(h, mpo.adjoint(h)), beta=-1.)
    history, solves = [tn.norm(residual)], []
    tolerance = max(solver.get("atol", 1e-12), solver.get("rtol", 1e-7) * size)
    for _ in range(updates):
        if history[-1] <= tolerance:
            break
        source = hermitian_round(residual, residual.bond_dimension())
        dh, info = davidson_force_mpo(h, source, **solver)
        solves.append(info)
        for alpha in (1., .5, .25, .125, .0625):
            candidate = hermitian_round(tn.add(h, dh, beta=alpha), chi)
            defect = tn.add(x, _product(candidate, mpo.adjoint(candidate)), beta=-1.)
            dist = tn.norm(defect)
            if dist < history[-1] * (1 - 1e-12):
                h, residual = candidate, defect
                history.append(dist)
                break
        else:
            break
    return h, dict(witness_distance=history[-1], history=history, solves=solves)
