"""Fermion pump forces on a paired physical-site MPS, including vacuum rank opening."""

from copy import copy
from functools import lru_cache
from math import sqrt
import numpy as np
from scipy.linalg import solve_sylvester
from scipy.sparse.linalg import LinearOperator, minres
from factor_tdvp.tangent_solver import tn
from cp_accuracy_refinement import hermitian_round
from galerkin_sylvester_tdvp.tangent_frame import TangentFrame
from ..coherent import make_fermion
from ..spcg_galerkin_scaling.projected_solver import Problem
from ..root_only_certified.coherent_algebra import multiply, dark_projector

I = np.eye(2)
Z = np.diag([1.0, -1.0])
CRE = np.array([[0.0, 0.0], [1.0, 0.0]])
UNIT = np.eye(4)
PARITY = np.kron(Z, Z)
LEFT_PARITY = np.kron(Z, I)
RIGHT_PARITY = np.kron(I, Z)


@lru_cache(None)
def gain(n):
    jumps = np.eye(n)[:-1] + np.eye(n, k=1)[:-1]
    return jumps.T @ jumps


@lru_cache(None)
def bright(n):
    dark = (-1.0) ** np.arange(n) / sqrt(n)
    return np.linalg.qr(dark[:, None], mode="complete")[0][:, 1:]


def real(x):
    # Real root and generator; remove only arithmetic imaginary noise.
    out = copy(x)
    out.tensors = [np.real_if_close(a, tol=1e4) for a in x.tensors]
    return out


def transfer(env, core, op):
    ac = np.tensordot(op, core, axes=(1, 1)).transpose(1, 0, 2)
    temp = (env @ ac.reshape(ac.shape[0], -1)).reshape(ac.shape)
    return core.conj().reshape(-1, core.shape[-1]).T @ temp.reshape(-1, temp.shape[-1])


def moments(x):
    """Equal-time physical contractions of X, never a separately propagated covariance."""
    n = x.n
    suffix = [None] * (n + 1)
    suffix[n] = np.ones((1, 1))
    for i in range(n - 1, -1, -1):
        a = x.tensors[i]
        suffix[i] = np.einsum(
            "asr,rt,bst->ab", a.conj(), suffix[i + 1], a, optimize=True
        )
    c = np.zeros((n, n))
    s = c.copy()
    unit = par = np.ones((1, 1))
    for i, a in enumerate(x.tensors):
        close = lambda env, j: float(np.sum(env * suffix[j + 1]).real)
        c[i, i] = close(transfer(unit, a, np.kron(CRE @ CRE.T, I)), i)
        s[i, i] = close(transfer(par, a, np.kron(CRE, CRE)), i)
        ec = transfer(unit, a, np.kron(CRE @ Z, I))
        es = transfer(par, a, np.kron(CRE, Z))
        for j in range(i + 1, n):
            b = x.tensors[j]
            c[i, j] = c[j, i] = close(transfer(ec, b, np.kron(CRE.T, I)), j)
            s[i, j] = s[j, i] = close(transfer(es, b, np.kron(I, CRE)), j)
            ec = transfer(ec, b, LEFT_PARITY)
            es = transfer(es, b, RIGHT_PARITY)
        unit = transfer(unit, a, UNIT)
        par = transfer(par, a, PARITY)
    norm2 = float(unit[0, 0].real)
    return c / norm2, s / norm2


def moments_sweep(x):
    """Contract all open Jordan–Wigner endpoints together in spatial order."""
    right = [None] * (x.n + 1)
    right[-1] = np.ones((1, 1))
    for j in reversed(range(x.n)):
        a = x.tensors[j]
        right[j] = sum(a[:, p].conj() @ right[j + 1] @ a[:, p].T for p in range(4))
    c = np.zeros((x.n, x.n))
    s = np.zeros_like(c)
    e = [np.zeros((0, 1, 1), complex), np.zeros((0, 1, 1), complex)]
    prefix = [np.ones((1, 1)), np.ones((1, 1))]
    heads = (np.kron(CRE @ Z, I), np.kron(CRE, Z))
    tails = (np.kron(CRE.T, I), np.kron(I, CRE))
    onsite = (np.kron(CRE @ CRE.T, I), np.kron(CRE, CRE))
    for j, a in enumerate(x.tensors):
        for k, (m, par, init) in enumerate(
            zip((c, s), (LEFT_PARITY, RIGHT_PARITY), (UNIT, PARITY))
        ):

            def close(op):
                return sum(
                    op[p, q] * (a[:, p].conj() @ right[j + 1] @ a[:, q].T)
                    for p, q in zip(*np.nonzero(op))
                )

            m[j, j] = np.sum(prefix[k] * close(onsite[k])).real
            m[:j, j] = m[j, :j] = np.einsum("iab,ab->i", e[k], close(tails[k])).real
            advanced = sum(
                par[p, p] * (a[:, p].conj().T @ e[k] @ a[:, p]) for p in range(4)
            )
            head = transfer(prefix[k], a, heads[k])
            e[k] = np.concatenate((advanced, head[None]), axis=0)
            prefix[k] = transfer(prefix[k], a, init)
    return c / right[0][0, 0].real, s / right[0][0, 0].real


def coefficient(x, fast=False):
    c, s = moments_sweep(x) if fast else moments(x)
    b = bright(x.n)
    cb = b.T @ c @ b
    g = gain(x.n)
    rhs = b.T @ (s @ g + g @ s) @ b * 0.5
    k = solve_sylvester(cb, cb, rhs)
    return b @ ((k + k.T) * 0.5) @ b.T


def pair_ops(n, k, rotate=True):
    """Apply sum k_ij c_i^dag X c_j and optionally subtract its adjoint map.

    The rail crossing cut i stores the row space of k[:i,i:], compressed by SVD.
    Local Jordan-Wigner strings are applied to both physical legs.
    """
    bases = [np.zeros((0, n))]
    for i in range(1, n):
        _, v, vt = np.linalg.svd(k[:i, i:], full_matrices=False)
        bases.append(vt[v > 2e-14 * max(1.0, np.max(abs(k)))])
    bases.append(np.zeros((0, 0)))
    ladders = [(CRE, 1.0)] + ([(CRE.T, -1.0)] if rotate else [])
    for i in range(n):
        l, r = bases[i], bases[i + 1]
        nl, nr = len(l), len(r)
        lanes = 2 * len(ladders)
        w = np.zeros((2 + lanes * nl, 4, 4, 2 + lanes * nr))
        w[0, :, :, 0] = PARITY
        w[1, :, :, 1] = UNIT
        for z, (e, sgn) in enumerate(ladders):
            w[0, :, :, 1] += sgn * k[i, i] * np.kron(e, e)
            for side in range(2):
                j = 2 * z + side
                sl = slice(2 + j * nl, 2 + (j + 1) * nl)
                sr = slice(2 + j * nr, 2 + (j + 1) * nr)
                head = np.kron(e, Z) if side == 0 else np.kron(Z, e)
                tail = np.kron(I, e) if side == 0 else np.kron(e, I)
                mid = RIGHT_PARITY if side == 0 else LEFT_PARITY
                w[0, :, :, sr] = head[:, :, None] * (sgn * (k[i, i + 1 :] @ r.T))
                if nl:
                    w[sl, :, :, 1] = tail[None, :, :] * l[:, 0, None, None]
                if nr and nl:
                    w[sl, :, :, sr] = np.einsum("lr,ab->labr", l[:, 1:] @ r.T, mid)
        if i == 0:
            w = w[:1]
        if i == n - 1:
            w = w[:, :, :, 1:2]
        yield w


def pair_action(x, k, rotate=True):
    n = x.n
    out = copy(x)
    cores = []
    for w, a in zip(pair_ops(n, k, rotate), x.tensors):
        core = np.einsum("puvq,avb->paubq", w, a, optimize=True).transpose(
            0, 1, 2, 4, 3
        )
        cores.append(
            core.reshape(w.shape[0] * a.shape[0], 4, w.shape[-1] * a.shape[-1])
        )
    out.tensors = cores
    out.center = n - 1
    out.max_bond = out.bond_dimension()
    return out


def cut(x, cap):
    return real(tn.compress(x, cap, tolerance=1e-13)[0])


def normalize(x, cap):
    return real(hermitian_round(x, cap, normalize=True))


@lru_cache(None)
def empty_dark(n):
    return cut(dark_projector(n), 4)


def retract_support(x, cap):
    """Approximate P X P as a normalized spatial MPO, then measure residual leakage offline."""
    from factor_tdvp.tangent_solver import mpo

    p = empty_dark(x.n)
    xp = cut(mpo.multiply(x, p), max(2 * cap, 8))
    pxp = cut(mpo.multiply(p, xp), max(2 * cap, 8))
    return normalize(pxp, cap)


def opening(n, h, cap):
    """Positive independent-jump expansion from the vacuum in physical-site tensors."""
    v, u = np.linalg.eigh(gain(n))
    v = np.where(v > 1e-12, v, 0.0)
    k = (u @ (np.diag(np.sqrt(h * v) * (1 + h * v / 4)))) @ u.T
    x = term = tn.vacuum(n)
    for j in range(1, n):
        term = cut(tn.scale(pair_action(term, k, False), 1 / j), cap)
        x = cut(tn.add(x, term), cap)
    return normalize(x, cap)


def tangent_force(x, cap, correct=0, exact=False, trust=None, fast=False):
    """Project a local canonical-root lift onto the physical two-site variation space.

    Optionally refine its coordinates with the full projected Sylvester residual.
    The initial vector reads only the spatial root and the jump Gram.
    """
    kpair = coefficient(x, fast)
    if fast:
        from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
        from ..projected import _COORDS

        ops = list(pair_ops(x.n, kpair))
    else:
        force = pair_action(x, kpair)
    if correct:
        if exact:
            from .pump_projected import rhs

            problem = Problem(x, x, "none", 1e-12)
            b = rhs(problem.space, x)
        else:
            rho = cut(multiply(x, x), 2 * cap)
            source = real(hermitian_round(model(x.n).mpo_rhs(rho), 2 * cap))
            problem = Problem(x, source, "none", 1e-12)
            b = problem.b
        if fast:
            transformed = [
                np.einsum("ps,lsir->lpir", _COORDS.conj(), o, optimize=True)
                for o in ops
            ]
            v0 = problem.space.restrict(
                encode_action(problem.space.frame, transformed, x)
            )
        else:
            v0 = problem.space.encode(force)
        r = b - problem.apply(v0)
        before = np.linalg.norm(r) / max(1e-14, np.linalg.norm(b))
        v = v0
        if before > 2e-7:

            def mv(v):
                return problem.apply(v)

            op = LinearOperator((len(v), len(v)), matvec=mv, dtype=float)
            dv, _ = minres(op, r, rtol=1e-5, maxiter=correct)
            if trust is not None:
                radius = trust * np.linalg.norm(v0)
                dv *= min(1.0, radius / max(1e-300, np.linalg.norm(dv)))
            v = v0 + dv
        after = np.linalg.norm(b - problem.apply(v)) / max(1e-14, np.linalg.norm(b))
        projected = problem.space.decode(v)
    else:
        frame = TangentFrame(x, "two")
        projected = (
            frame.decode(encode_action(frame, ops, x)) if fast else frame.project(force)
        )
        before = after = None
    k, discard = tn.compress(projected, 2 * cap, tolerance=1e-13)
    k = real(k)
    bound = None
    if correct:
        # Normalizing the retracted root removes its radial derivative. This
        # allowance includes that removal and the actual velocity cut.
        radial = abs(tn.overlap(x, k).real)
        bound = after + 2 * (discard["discarded_bound"] + radial) / max(
            1e-14, np.linalg.norm(b)
        )
    return k, dict(
        projected_residual_before=before,
        projected_residual_after=after,
        projected_residual_with_cut_and_radial_upper=bound,
    )


@lru_cache(None)
def model(n):
    return make_fermion(n)


def run(
    n,
    cap,
    times,
    opening_dt=0.001,
    ds=0.10,
    corrections=0,
    order=4,
    exact=False,
    trust=None,
    max_dt=None,
    fast=False,
    step_observer=None,
    dark_retract=False,
):
    """Projected Runge–Kutta in s=sqrt(t); emit only actual physical-site roots."""
    times = sorted(set(times))
    if (
        not isinstance(n, (int, np.integer))
        or n < 2
        or not isinstance(cap, (int, np.integer))
        or cap < 1
    ):
        raise ValueError("expected at least two sites and a positive integral bond cap")
    if (
        not isinstance(corrections, (int, np.integer))
        or corrections < 0
        or order not in (2, 4)
    ):
        raise ValueError("invalid correction count or integration order")
    if (
        not np.isfinite(ds)
        or ds <= 0
        or any(
            v is not None and (not np.isfinite(v) or v <= 0) for v in (trust, max_dt)
        )
    ):
        raise ValueError(
            "width and optional integration bounds must be finite and positive"
        )
    if not times or any(not np.isfinite(v) or v < 0 for v in times):
        raise ValueError("expected a nonempty finite nonnegative time grid")
    if not 0 < opening_dt <= times[-1] or any(0 < t < opening_dt for t in times):
        raise ValueError("observation grid must include a separate opening")
    x = tn.vacuum(n)
    yield 0.0, x, dict(kind="vacuum", steps=0)
    x = opening(n, opening_dt, cap)
    if dark_retract:
        x = retract_support(x, cap)
    yield opening_dt, x, dict(kind="opening", steps=0)
    t = opening_dt
    steps = 0
    for end in times:
        if end <= t:
            continue
        receipts = []
        while t < end:
            ss = sqrt(t)
            h = min(ds, sqrt(end) - ss, 0.22 * ss)
            if max_dt is not None:
                h = min(h, max_dt / (sqrt(t + max_dt) + ss))
            f, a = tangent_force(x, cap, corrections, exact, trust, fast)
            mid = normalize(tn.add(x, f, beta=h * ss), cap)
            fm, b = tangent_force(mid, cap, corrections, exact, trust, fast)
            receipts.extend([a, b])
            if order == 2:
                x = normalize(tn.add(x, fm, beta=2 * h * (ss + 0.5 * h)), cap)
            elif order == 4:
                mid = normalize(tn.add(x, fm, beta=h * (ss + 0.5 * h)), cap)
                fg, c = tangent_force(mid, cap, corrections, exact, trust, fast)
                endguess = normalize(tn.add(x, fg, beta=2 * h * (ss + 0.5 * h)), cap)
                fl, d = tangent_force(endguess, cap, corrections, exact, trust, fast)
                receipts.extend([c, d])
                weighted = tn.add(f, fl, alpha=ss, beta=ss + h)
                middle = tn.add(fm, fg)
                weighted = cut(
                    tn.add(weighted, middle, beta=2 * (ss + 0.5 * h)), 2 * cap
                )
                x = normalize(tn.add(x, weighted, beta=h / 3), cap)
            else:
                raise ValueError("order must be two or four")
            t = end if abs(sqrt(end) - ss - h) < 1e-13 else (ss + h) ** 2
            if dark_retract:
                x = retract_support(x, cap)
            steps += 1
            if step_observer is not None:
                step_observer(t, x)
        yield t, x, dict(kind="tdvp", steps=steps, stages=receipts)
