"""Davidson residual expansions for a Hermitian Sylvester linear system.

This full-force backend stores small-chain operator matrices. It never forms
the Liouville-space matrix or diagonalizes X to obtain the force. A
rank-revealing QR fixes the kernel-kernel gauge for singular Hermitian X.
"""
import numpy as np
from scipy.linalg import qr


def herm(a):
    return (a + a.conj().T) / 2


def davidson_force(x, rhs, *, rtol=1e-8, atol=1e-12, maxiter=80, space=18,
                   precondition=True, rank_rtol=1e-12):
    """Return a Hermitian force and independently measured residuals.

    Solve a least-squares problem over accumulated search directions. At a
    restart keep the entire current approximation as an affine offset. For a
    positive semidefinite coefficient the kernel gauge selects the compatible
    minimum-norm solution, subject to convergence and the QR rank threshold.
    """
    x, rhs = np.asarray(x), np.asarray(rhs)
    if x.ndim != 2 or x.shape[0] != x.shape[1] or x.shape != rhs.shape:
        raise ValueError("x and rhs must be square matrices of the same shape")
    for a in (x, rhs):
        if not np.isfinite(a).all() or np.linalg.norm(a - a.conj().T) > 1e-10 * max(1., np.linalg.norm(a)):
            raise ValueError("expected finite Hermitian x and rhs")
    if (not np.isfinite([rtol, atol, rank_rtol]).all() or not 0 < rtol < 1 or
            not 0 <= rank_rtol < 1 or atol < 0 or int(maxiter) != maxiter or
            int(space) != space or maxiter < 1 or space < 1):
        raise ValueError("invalid solver tolerances or subspace budget")
    x, rhs = herm(x), herm(rhs)
    q, r, _ = qr(x, pivoting=True, mode="full")
    pivots = abs(np.diag(r))
    rank = int(np.sum(pivots > rank_rtol * max(pivots, default=0.)))
    kernel = q[:, rank:]

    def range_part(v):
        if kernel.shape[1]:
            return v - kernel @ (kernel.conj().T @ v @ kernel) @ kernel.conj().T
        return v

    target = range_part(rhs)
    null_forcing = float(np.linalg.norm(rhs - target))
    target_norm = np.linalg.norm(target)
    threshold = max(atol, rtol * target_norm)
    diag = np.diag(x).real
    denominator = diag[:, None] + diag[None, :]
    # The floor affects only the search direction. Projected minimization and
    # every convergence check use the original Sylvester operator.
    floor = max(np.finfo(float).eps, 1e-8 * np.max(abs(denominator)))
    safe = np.where(denominator < 0, -1., 1.) * np.maximum(abs(denominator), floor)
    directions, images, history = [], [], []
    offset = np.zeros_like(target)
    anchor_residual = target.copy()
    fit, residual = offset.copy(), anchor_residual.copy()
    status = "iteration_limit"
    for _ in range(maxiter):
        if np.linalg.norm(residual) <= threshold:
            status = "converged"
            break
        # Approximate the residual correction S_x(delta)=r with its
        # matrix-unit diagonal, then reorthogonalize in Frobenius geometry.
        direction = range_part(residual / safe) if precondition else residual.copy()
        before = np.linalg.norm(direction)
        for _pass in range(2):
            for v in directions:
                direction -= np.vdot(v, direction).real * v
        length = np.linalg.norm(direction)
        if length <= 64 * np.finfo(float).eps * max(before, np.finfo(float).tiny):
            status = "stagnated"
            break
        direction /= length
        directions.append(direction)
        images.append((x @ direction + direction @ x).ravel())
        design = np.stack(images, axis=1)
        # Hermitian columns have real inner products, also for complex inputs.
        rhs_flat = anchor_residual.ravel()
        real_design = np.concatenate((design.real, design.imag))
        coeff = np.linalg.lstsq(real_design, np.concatenate((rhs_flat.real, rhs_flat.imag)),
                                rcond=None)[0]
        fit = offset + np.tensordot(coeff, np.stack(directions), axes=1)
        residual = herm(target - (x @ fit + fit @ x))
        history.append(float(np.linalg.norm(residual)))
        if len(directions) == space:
            offset, anchor_residual = fit.copy(), residual.copy()
            directions.clear()
            images.clear()
    if np.linalg.norm(residual) <= threshold:
        status = "converged"
    if null_forcing > max(atol, rtol * np.linalg.norm(rhs)):
        status = "incompatible_kernel"
    full = np.linalg.norm(rhs - (x @ fit + fit @ x))
    return herm(fit), dict(status=status, iterations=len(history), history=history, preconditioned=bool(precondition),
                           null_forcing=null_forcing, numerical_rank=rank,
                           residual_abs=float(full), full_residual=float(full / max(np.linalg.norm(rhs), atol, 1e-300)))


def fit_witness(x, h, retract, *, rtol=1e-8, maxiter=80, updates=4, precondition=True):
    """At fixed X, solve H dH + dH H = X - H² and recheck after truncation."""
    if int(updates) != updates or updates < 0:
        raise ValueError("updates must be a nonnegative integer")
    threshold = max(1e-12, rtol * np.linalg.norm(x))
    distance = float(np.linalg.norm(x - h @ h.conj().T))
    history, solves = [distance], []
    for _ in range(updates):
        if distance <= threshold:
            break
        dh, info = davidson_force(h, herm(x - h @ h.conj().T), rtol=rtol,
                                  maxiter=maxiter, precondition=precondition)
        solves.append(info)
        for length in (1., .5, .25, .125, .0625):
            trial = retract(h + length * dh)
            new_distance = float(np.linalg.norm(x - trial @ trial.conj().T))
            if new_distance < distance:
                h, distance = trial, new_distance
                history.append(distance)
                break
        else:
            break
    return h, dict(witness_distance=distance, history=history, linear_solves=solves,
                   iterations=sum(i["iterations"] for i in solves), updates=len(history)-1,
                   status="converged" if distance <= threshold else "inexact")
