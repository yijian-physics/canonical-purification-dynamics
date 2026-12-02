"""Batched local jump fits for an open gain chain."""

from functools import lru_cache
import numpy as np
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from ..projected import _COORDS
from ..vacuum_spatial_tdvp.pump_spatial import pair_ops

_IDENT = np.eye(2)
_PARITY = np.diag([1.0, -1.0])
_CREATE = np.array([[0.0, 0.0], [1.0, 0.0]])
_RIGHT_CREATE = np.kron(_IDENT, _CREATE.T)
_LEFT_CREATE = np.kron(_CREATE, _IDENT)
_PREFIX_R = np.kron(_IDENT, _PARITY)
_PREFIX_L = np.kron(_PARITY, _IDENT)


def transfer(env, core, operator):
    """Advance independent left operator insertions as a stack of matrices."""
    return sum(
        operator[p, q] * (core[:, p, :].conj().T @ env @ core[:, q, :])
        for p, q in zip(*np.nonzero(operator))
    )


def band_grams(x, width, *, packed=False):
    """Gij=<Xci†,Xcj†>, Cij=<Xci†,cj†X> on the requested band."""
    suffix = [None] * (x.n + 1)
    suffix[-1] = np.ones((1, 1))
    for j in reversed(range(x.n)):
        a = x.tensors[j]
        suffix[j] = sum(
            a[:, p, :] @ suffix[j + 1] @ a[:, p, :].conj().T for p in range(4)
        )
    gram = np.zeros((x.n, 2 * width + 1), complex)
    cross = np.zeros_like(gram)
    for result, tail, middle, prefix_op in (
        (gram, _RIGHT_CREATE, _PREFIX_R, np.eye(4)),
        (cross, _LEFT_CREATE, _PREFIX_L, _PREFIX_R @ _PREFIX_L),
    ):
        prefix = np.ones((1, 1))
        opened = np.empty((0, 1, 1), complex)
        for j, a in enumerate(x.tensors):

            def close(env, op):
                right = sum(
                    op[p, q] * (a[:, q, :] @ suffix[j + 1] @ a[:, p, :].conj().T)
                    for p, q in zip(*np.nonzero(op))
                )
                return np.einsum("...ab,ba->...", env, right)

            result[j, width] = close(prefix, _RIGHT_CREATE.conj().T @ tail)
            if len(opened):
                k = j - len(opened)
                rows = np.arange(k, j)
                values = close(opened, tail)
                result[rows, width + j - rows] = values
                result[j, width + rows - j] = values.conj()
            opened = np.concatenate(
                (
                    transfer(opened[-max(width, 1) :], a, middle),
                    transfer(prefix, a, _RIGHT_CREATE.conj().T @ middle)[None],
                )
            )
            opened = opened[-width:] if width else opened[:0]
            prefix = transfer(prefix, a, prefix_op)
    if packed:
        return gram, cross
    return unpack(gram), unpack(cross)


def unpack(a):
    n, m = a.shape
    offsets = np.arange(m) - m // 2
    i, j = np.nonzero(
        (np.arange(n)[:, None] + offsets >= 0) & (np.arange(n)[:, None] + offsets < n)
    )
    out = np.zeros((n, n), a.dtype)
    out[i, i + offsets[j]] = a[i, j]
    return out


def fitted_band(x, gamma, radius):
    width = min(2 * radius + 1, x.n - 1)
    gram, cross = band_grams(x, width, packed=True)
    reach = min(radius + 1, x.n - 1)
    coeff = np.zeros((x.n, 2 * reach + 1), complex)
    for j in range(x.n):
        for length, rate in ((1, gamma), (2, 1.0)):
            if rate and j + length <= x.n:
                support = np.arange(j, j + length)
                buf = np.arange(max(0, j - radius), min(x.n, j + length + radius))
                rows = buf[:, None]
                local = gram[rows, width + buf - rows]
                target = cross[rows, width + support - rows].sum(axis=1)
                z = np.linalg.lstsq(local, target, rcond=1e-8)[0]
                coeff[support[:, None], reach + buf - support[:, None]] += (
                    0.5 * rate * z.conj()
                )
    coeff = coeff.real
    for d in range(1, reach + 1):
        u = coeff[:-d, reach + d]
        v = coeff[d:, reach - d]
        u[:] = (u + v) / 2
        v[:] = u
    return coeff


def coefficients(x, gamma, radius, dark=True):
    coeff = unpack(fitted_band(x, gamma, radius))
    if gamma == 0 and dark:
        # Exclude the known empty staggered mode in the seed.
        d = (-1.0) ** np.arange(x.n) / np.sqrt(x.n)
        w = coeff @ d
        coeff -= np.outer(d, w) + np.outer(w, d) - (d @ w) * np.outer(d, d)
    return coeff


@lru_cache(maxsize=32)
def rails_template(left, right):
    """Boundary-to-boundary paths with one lane per pending right endpoint."""
    w = np.zeros((2 + 4 * left, 4, 4, 2 + 4 * right), complex)
    changed = {}
    pauli = lambda a: _COORDS.conj() @ a
    w[0, :, :, 0] = pauli(np.kron(_PARITY, _PARITY))
    w[1, :, :, 1] = pauli(np.eye(4))
    for z, (e, sign) in enumerate(((_CREATE, 1.0), (_CREATE.T, -1.0))):
        for side in range(2):
            lane = 2 * z + side
            start = 2 + lane * right
            finish = 2 + lane * left
            head, tail, middle = (
                (np.kron(e, _PARITY), np.kron(_IDENT, e), _PREFIX_R)
                if side == 0
                else (np.kron(_PARITY, e), np.kron(e, _IDENT), _PREFIX_L)
            )
            changed[start] = sign * pauli(head)
            if left:
                w[finish, :, :, 1] = pauli(tail)
            for i in range(min(left - 1, right)):
                w[finish + i + 1, :, :, start + i] = pauli(middle)
    onsite = pauli(np.kron(_CREATE, _CREATE) - np.kron(_CREATE.T, _CREATE.T))
    return w, changed, onsite


def band_rails(a):
    n = a.shape[0]
    reach = a.shape[1] // 2
    for j in range(n):
        left = min(reach, n - j) if j else 0
        right = min(reach, n - j - 1)
        template, heads, onsite = rails_template(left, right)
        w = template.copy()
        w[0, :, :, 1] = a[j, reach] * onsite
        values = a[j, reach + 1 : reach + 1 + right]
        for start, head in heads.items():
            w[0, :, :, start : start + right] = head[:, :, None] * values
        if j == 0:
            w = w[:1]
        if j == n - 1:
            w = w[:, :, :, 1:2]
        yield w


def jump_seed(x, space, gamma, radius, dark):
    if gamma > 0:
        operators = list(band_rails(fitted_band(x, gamma, radius)))
    else:
        coeff = coefficients(x, gamma, radius, dark)
        operators = [
            np.einsum("ps,lsir->lpir", _COORDS.conj(), w, optimize=True)
            for w in pair_ops(x.n, coeff)
        ]
    return encode_action(space.frame, operators, x).real
