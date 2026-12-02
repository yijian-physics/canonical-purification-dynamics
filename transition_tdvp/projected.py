"""Real Hermitian tangent-space Sylvester solves for X and its monitoring factor H.

N spins are represented as N doubled sites. Projecting before inversion gives
the small real equation B* (C Bv + Bv C) = B*R, where B is a gauge-fixed
isometry at C. The zero-start LSMR iterate lies in the range of the projected
matrix and selects its minimum-norm least-squares solution on convergence.
The projected residual and the ambient residual are audited independently.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, lsmr

from factor_tdvp.tangent_solver import mpo, tn
from galerkin_sylvester_tdvp.galerkin_solver import _geometric_reduce
from galerkin_sylvester_tdvp.tangent_frame import TangentFrame
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from cp_accuracy_refinement import hermitian_round


_PAULI = np.stack([mpo.I, mpo.X, np.array([[0, -1j], [1j, 0]]), mpo.Z]) / np.sqrt(2)
_COORDS = _PAULI.reshape(4, 4)
# Local matrix elements tr(P_out |i><j| P_in) of left multiplication.
_LEFT = np.einsum("sik,tjk->sijt", _PAULI.conj(), _PAULI).reshape(4, 4, 4)


def _transform(value, change, real=False):
    out = tn.MPS(value.n, max_bond=value.bond_dimension())
    out.tensors = [np.einsum("ts,asb->atb", change, core) for core in value.tensors]
    if real:
        out.tensors = [core.real for core in out.tensors]
    out.center = value.center
    return out


def _relative(value, reference):
    return float(value / reference) if reference else float(value)


def _check_hermitian(value):
    size = tn.norm(value)
    skew = tn.distance(value, mpo.adjoint(value))
    if not np.isfinite(size + skew) or skew > 1e-10 * size:
        raise ValueError("Sylvester coefficients and targets must be finite Hermitian MPOs")
    return size


def _product(a, b):
    return _geometric_reduce(mpo.multiply(a, b))


def projected_force(x, rhs, *, mode="two", rtol=1e-7, atol=1e-12, maxiter=120):
    """Return a Hermitian tangent MPO and diagnostics for X F + F X = rhs.

    The argument rhs is the physical derivative evaluated at the current
    stage. No positivity floor enters the solve. A discarded singular
    direction is detected by the recomputed projected and physical residuals.
    """
    if x.n != rhs.n or mode not in ("one", "two"):
        raise ValueError("Expected equal chain lengths and a one- or two-site tangent")
    if (not np.isfinite([rtol, atol]).all() or not 0 < rtol < 1 or atol < 0
            or int(maxiter) != maxiter or maxiter < 1):
        raise ValueError("Invalid projected-solver tolerance or iteration limit")
    if _check_hermitian(x) == 0:
        raise ValueError("A zero root has no regular active-rank tangent frame")
    rhs_norm = _check_hermitian(rhs)

    # A real Pauli-string coefficient vector is precisely a Hermitian
    # operator. Real TT-SVD supplies a real tensor gauge, including when
    # the given Hermitian operator has complex individual cores.
    real_gauge = hermitian_round(x, x.bond_dimension())
    frame = TangentFrame(_transform(real_gauge, _COORDS.conj(), real=True), mode)
    left_action = [np.einsum("asb,ist->aitb", core, _LEFT) for core in x.tensors]
    target = frame.encode(_transform(rhs, _COORDS.conj())).real
    target_norm = float(np.linalg.norm(target))

    def apply(coords):
        direction = frame.decode(coords)
        # The two terms are global adjoints, with conjugate coefficients in
        # a Hermitian basis. Take the real part after the chain contraction.
        return 2 * encode_action(frame, left_action, direction).real

    matrix = LinearOperator((frame.dimension, frame.dimension), dtype=float,
                            matvec=apply, rmatvec=apply)
    threshold = max(atol, rtol * target_norm)
    stop, iterations = 0, 0
    if target_norm <= threshold:
        coords = np.zeros_like(target)
    else:
        # No regularization or inverse approximation. The two matvecs are
        # identical by self-adjointness. Disable the condition-number exit.
        # LSMR's backward-error test includes atol*||A||*||v||. Keep this
        # term small so a large force does not mask an excessive residual.
        result = lsmr(matrix, target, atol=1e-5 * rtol, btol=0.5 * rtol,
                      conlim=0., maxiter=int(maxiter))
        coords, stop, iterations = result[:3]

    velocity = _geometric_reduce(_transform(frame.decode(coords), _COORDS.T))
    left = _product(x, velocity)
    residual = _geometric_reduce(tn.add(tn.add(left, mpo.adjoint(left)), rhs, beta=-1.))
    full_abs = tn.norm(residual)
    projected_abs = float(np.linalg.norm(frame.encode(_transform(residual, _COORDS.conj())).real))
    if projected_abs <= threshold * (1 + 1e-6) + 20 * np.finfo(float).eps * rhs_norm:
        status = "converged"
    elif stop in (0, 2, 5):
        status = "inconsistent"
    elif stop == 7:
        status = "iteration_limit"
    else:
        status = "residual_above_tolerance"
    full_resolved = full_abs <= max(atol, rtol * rhs_norm) * (1 + 1e-6)
    equation_status = ("resolved" if full_resolved else "outside_tangent_or_support"
                       if status == "converged" else "projected_solve_unresolved")
    return velocity, dict(status=status, equation_status=equation_status,
                          full_equation_resolved=bool(full_resolved),
                          iterations=int(iterations), lsmr_stop=int(stop),
                          dimension=frame.dimension, projected_residual_abs=projected_abs,
                          projected_residual=_relative(projected_abs, target_norm),
                          full_residual_abs=full_abs, full_residual=_relative(full_abs, rhs_norm),
                          projected_rhs_norm=target_norm, rhs_norm=rhs_norm)


def projected_witness(x, h, chi, *, mode="two", rtol=1e-7, atol=1e-12,
                      maxiter=120, max_newton=6):
    """Fit a Hermitian H by projected Newton updates at fixed X.

    The derivative of H² is H Δ + Δ H. Retract a damped tangent direction
    to bond chi and keep it only if the actual ||X-HH†|| decreases. A finite
    residual upper-bounds ||X_-||_F, even if the Newton fit stalls.
    """
    if h.n != x.n or int(chi) != chi or chi < 1 or int(max_newton) != max_newton or max_newton < 0:
        raise ValueError("Invalid witness chain length, bond or update limit")
    if (mode not in ("one", "two") or not np.isfinite([rtol, atol]).all()
            or not 0 < rtol < 1 or atol < 0 or int(maxiter) != maxiter or maxiter < 1):
        raise ValueError("Invalid witness solver options")
    size = _check_hermitian(x)
    _check_hermitian(h)
    threshold = max(atol, rtol * size)

    def defect(factor):
        square = _product(factor, mpo.adjoint(factor))
        return _geometric_reduce(tn.add(x, square, beta=-1.))

    factor = hermitian_round(h, int(chi))
    residual = defect(factor)
    distance = tn.norm(residual)
    initial = distance
    iterations, updates = 0, 0
    solves = []
    status = "update_limit"
    for _ in range(int(max_newton)):
        if distance <= threshold:
            break
        if tn.norm(factor) == 0:
            status = "zero_factor"
            break
        # X and HH† are Hermitian. Their difference can be small compared
        # with roundoff in the separate products. Build its Hermitian part
        # explicitly for the solve, and keep the raw defect for all audits.
        target = hermitian_round(residual, residual.bond_dimension())
        update, audit = projected_force(factor, target, mode=mode, rtol=rtol,
                                        atol=atol, maxiter=maxiter)
        iterations += audit["iterations"]
        solves.append(audit)
        for alpha in (1., .5, .25, .125, .0625, .03125):
            trial = hermitian_round(tn.add(factor, update, beta=alpha), int(chi))
            trial_residual = defect(trial)
            trial_distance = tn.norm(trial_residual)
            if trial_distance < distance * (1 - 10 * np.finfo(float).eps):
                factor, residual, distance = trial, trial_residual, trial_distance
                updates += 1
                break
        else:
            status = "stalled"
            break
    if distance <= threshold:
        status = "converged"
    return factor, dict(status=status, iterations=iterations, updates=updates,
                        witness_distance=distance, initial_distance=initial, linear_solves=solves)
