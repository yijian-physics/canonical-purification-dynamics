"""Charge the S120 diagonal invariant with binary-rank environments."""

from copy import copy
import numpy as np
from factor_tdvp.tangent_solver import tn
from cp_accuracy_refinement import hermitian_round
from ..coherent_long_time import tdvp


def contracted_diagonal(x):
    """Exact 2^N diag(XX†)-1 with a QR after each binary output index.

    A prefix with j sites has just 2^j physical rows. No tensor with two
    consecutive virtual chi² legs is stored. The local diagonal is then
    embedded into an ordinary paired-index MPO.
    """
    carry = np.ones((1, 1, 1))
    tensors = []
    for i, a in enumerate(x.tensors):
        dl, _, dr = a.shape
        a = a.reshape(dl, 2, 2, dr)
        core = 2 * np.einsum("lac,aijb,cijd->libd", carry, a, a.conj(), optimize=True)
        flat = core.reshape(len(carry) * 2, dr * dr)
        if i + 1 < x.n:
            q, r = np.linalg.qr(flat, mode="reduced")
            q = q.reshape(len(carry), 2, -1)
            carry = r.reshape(q.shape[-1], dr, dr)
        else:
            q = flat.reshape(len(carry), 2, 1)
        paired = np.zeros((q.shape[0], 4, q.shape[-1]), dtype=q.dtype)
        paired[:, ::3, :] = q
        tensors.append(paired)
    d = copy(x)
    d.tensors = tensors
    d.center = x.n - 1
    d.max_bond = d.bond_dimension()
    return tn.add(d, tdvp.identity(x.n), beta=-1.0)


def balanced(x, cap, iterations=2):
    work = max(6, 2 * cap)
    defect = contracted_diagonal(x)
    init = length = tn.norm(defect) / tdvp.scaled_length(x.n)
    displacement = 0.0
    accepted = 0
    for _ in range(iterations):
        if length < 5e-13:
            break
        err = tdvp.cut(defect, work)
        for alpha in (0.25, 0.125):
            w = tn.add(tdvp.identity(x.n), err, beta=-alpha)
            left = tdvp.cut(tdvp.multiply(w, x), work)
            trial = hermitian_round(tdvp.multiply(left, w), cap, normalize=True)
            d = contracted_diagonal(trial)
            end = tn.norm(d) / tdvp.scaled_length(x.n)
            if end < 0.99 * length:
                break
        else:
            break
        displacement += tn.distance(x, trial)
        x, defect, length = trial, d, end
        accepted += 1
    return x, dict(
        before=init, after=length, accepted=accepted, displacement=displacement
    )
