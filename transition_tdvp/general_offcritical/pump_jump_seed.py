"""Optional finite-range variational seed in the span of pump jump pairs."""

from functools import lru_cache
import numpy as np
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from ..projected import _COORDS
from ..vacuum_spatial_tdvp.pump_spatial import pair_ops
from .local_response import environments, marginal


@lru_cache(maxsize=16)
def local_jumps(width):
    """Jordan-Wigner representation of the supplied onsite creation operators."""
    jumps = []
    for j in range(width):
        out = np.ones((1, 1))
        for k in range(width):
            a = (
                np.diag([1.0, -1.0])
                if k < j
                else np.array([[0.0, 0.0], [1.0, 0.0]])
                if k == j
                else np.eye(2)
            )
            out = np.kron(out, a)
        jumps.append(out)
    return np.stack(jumps)


def fit_pairs(rho, source, jumps):
    """Fit signed jump-pair rotations to the local Hermitian Sylvester force."""
    p, u = np.linalg.eigh((rho + rho.conj().T) / 2)
    s = np.sqrt(np.maximum(p, 0.0))
    sums = s[:, None] + s
    rhs = u.conj().T @ source @ u
    f = (
        u
        @ np.divide(
            rhs, sums, out=np.zeros_like(rhs), where=sums > 1e-10 * max(1.0, s.max())
        )
        @ u.conj().T
    )
    root = (u * s) @ u.conj().T
    width = len(jumps)
    columns = []
    for i in range(width):
        for j in range(i, width):
            a, b = jumps[i], jumps[j]
            op = a @ root @ b.T - a.T @ root @ b
            columns.append((op if i == j else op + op.conj().T).real.ravel())
    coeff = np.linalg.lstsq(np.array(columns).T, f.real.ravel(), rcond=1e-8)[0]
    k = np.zeros((width, width))
    k[np.triu_indices(width)] = coeff
    return k + np.triu(k, 1).T


def jump_seed(x, space, gamma, radius):
    """Sum patch fits and project the resulting pair rotation onto the current frame."""
    left, right = environments(x)
    windows = {}
    for j in range(x.n):
        for size, rate in ((1, gamma), (2, 1.0)):
            if j + size > x.n or not rate:
                continue
            start = max(0, j - radius)
            stop = min(x.n, j + size + radius)
            windows.setdefault((start, stop), []).append((j - start, size, rate))
    coeff = np.zeros((x.n, x.n))
    for (start, stop), terms in windows.items():
        width = stop - start
        rho = marginal(x, left, right, start, width)
        jumps = local_jumps(width)
        source = np.zeros_like(rho)
        for j, size, rate in terms:
            jump = sum(jumps[j : j + size])
            loss = jump.T @ jump
            source += rate * (jump @ rho @ jump.T - (loss @ rho + rho @ loss) / 2)
        coeff[start:stop, start:stop] += fit_pairs(rho, source, jumps)
    ops = [
        np.einsum("ps,lsir->lpir", _COORDS.conj(), w, optimize=True)
        for w in pair_ops(x.n, coeff)
    ]
    return encode_action(space.frame, ops, x).real
