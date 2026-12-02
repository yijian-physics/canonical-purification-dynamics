"""Saturated physical tensor-train center coordinates for bounded full-bond Krylov solves.

Every coefficient lives in one center tensor of an MPO with fixed orthonormal
identity prefix and suffix tensors. Local superoperator MPOs act on that tensor
by site contractions. This optimization needs exponential complete bond rank
and never participates in a capped ambient solve or a restricted Galerkin solve.
"""

from functools import lru_cache
import numpy as np
from scipy.sparse.linalg import LinearOperator, minres, lsmr
from factor_tdvp.tangent_solver import tn, mpo
from ..projected import _COORDS, _LEFT, _transform
from ..spcg_galerkin_scaling.projected_solver import _solver


@lru_cache(maxsize=8)
def _isometries(n):
    m = n // 2
    left = [np.eye(4 ** (j + 1)).reshape(4**j, 4, -1) for j in range(m)]
    right = [
        np.eye(4 ** (n - j)).reshape(-1, 4, 4 ** (n - j - 1)) for j in range(m + 1, n)
    ]
    return left, right


def encode(a):
    """Change to an independent complete Pauli prefix/suffix gauge."""
    n = a.n
    m = n // 2
    cores = _transform(a, _COORDS.conj()).tensors
    left = np.ones((1, 1))
    for c in cores[:m]:
        left = (left @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[-1])
    right = np.ones((1, 1))
    for c in reversed(cores[m + 1 :]):
        right = (c @ right).reshape(c.shape[0], -1)
    z = left @ (cores[m] @ right).reshape(cores[m].shape[0], -1)
    return z.real.ravel()


def decode(z, n):
    left, right = _isometries(n)
    m = n // 2
    a = tn.MPS(n, max_bond=4**m)
    a.tensors = left + [z.reshape(4**m, 4, -1)] + right
    a.center = m
    return _transform(a, _COORDS.T)


def op_apply(ops, z):
    out = z.reshape(1, 1, -1)
    for core in ops:
        p, a, _ = out.shape
        out = np.tensordot(
            out.reshape(p, a, 4, -1), core, axes=([1, 2], [0, 2])
        ).transpose(0, 2, 3, 1)
        out = out.reshape(p * 4, core.shape[-1], -1)
    return out.ravel().real


def solve(
    x, rhs, prior, metric, shift, goal, maxiter, pos, minimum_norm, trust, split=False
):
    n = x.n
    if split:
        from . import force_split

        transform = lambda a: force_split.pack(force_split.contiguous(a), n)
        untransform = lambda v: force_split.center_mpo(force_split.unpack(v, n), n)
        action, split_pre = force_split.actions(x, metric, shift)
    else:
        transform = encode
        untransform = lambda v: decode(v, n)
        ops = [np.einsum("asb,ist->aitb", c, _LEFT) for c in x.tensors]
        action = lambda z: 2 * op_apply(ops, z) + shift * z
    b = transform(rhs)
    y0 = transform(prior) if prior is not None else np.zeros_like(b)
    calls = 0

    def apply(z):
        nonlocal calls
        calls += 1
        return action(z)

    r = b - apply(y0) if prior is not None else b
    initial = np.linalg.norm(r)
    corr = np.zeros_like(b)
    method = (
        "center_pcg" if pos else ("center_lsmr" if minimum_norm else "center_minres")
    )
    count = 0
    breakdown = False
    if initial > goal and maxiter:
        if split:
            pre = split_pre
        elif metric == "product":
            weights = mpo.product_preconditioner(x)
            wp = [
                (_COORDS.conj() @ np.kron(w, w.T) @ _COORDS.T).reshape(1, 4, 4, 1)
                for w in weights
            ]
            pre = lambda z: op_apply(wp, z)
        elif metric == "pair":
            from .force_metric import pair_maps, pauli_ops

            wp = pauli_ops(pair_maps(x))
            pre = lambda z: op_apply(wp, z)
        elif metric == "jacobi":
            # Diagonal of the full Pauli K: each normalized Pauli string
            # squares to I/d. The shift therefore supplies only a scalar.
            diag = abs(2 * mpo.trace(x).real * 2.0 ** (-n) + shift)
            pre = lambda z: z / max(diag, 1e-14)
        else:
            pre = lambda z: z
        if pos:
            corr, count, flag = _solver(
                apply, r, pre, "pcg", goal / initial, 1e-16, maxiter
            )
            breakdown = flag == -1
        if not pos or (breakdown and count < maxiter):
            op = LinearOperator(
                (len(b), len(b)), matvec=apply, rmatvec=apply, dtype=float
            )
            if minimum_norm:
                corr, _, count, *_ = lsmr(
                    op,
                    r,
                    atol=1e-5 * goal / initial,
                    btol=0.5 * goal / initial,
                    conlim=0,
                    maxiter=maxiter,
                )
            else:
                nr = [0]

                def counted(_):
                    nr[0] += 1

                metric_op = (
                    LinearOperator(op.shape, matvec=pre, dtype=float)
                    if metric != "identity"
                    else None
                )
                z, _ = minres(
                    op,
                    r - apply(corr) if breakdown else r,
                    M=metric_op,
                    rtol=min(0.1, 0.05 * goal / initial),
                    maxiter=maxiter - count,
                    callback=counted,
                )
                corr += z
                count += nr[0]
                if breakdown:
                    method = "center_pcg_then_minres"
    scale = 1.0
    if prior is not None and trust is not None:
        scale = min(1.0, trust * np.linalg.norm(y0) / max(np.linalg.norm(corr), 1e-300))
    y = y0 + scale * corr

    def original(a, original_rhs=None):
        v = transform(a)
        target = b if original_rhs is None else transform(original_rhs)
        return float(np.linalg.norm(action(v) - shift * v - target))

    residual = np.linalg.norm(apply(y) - shift * y - b)
    return untransform(y), dict(
        audit=original,
        calls=calls,
        count=count,
        method=method,
        breakdown=breakdown,
        trust_scale=scale,
        initial=initial,
        residual=residual,
    )
