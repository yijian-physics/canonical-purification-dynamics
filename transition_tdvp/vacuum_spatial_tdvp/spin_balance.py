"""Optional physical-site retraction toward S120's conserved numerical diagonal."""

import numpy as np
from factor_tdvp.tangent_solver import tn
from cp_accuracy_refinement import hermitian_round
from ..coherent_long_time import tdvp


def relative_diagonal(x):
    """MPO with diagonal 2**n * diag(X X†) - 1, built from local tensors."""
    d = tn.MPS(x.n, max_bond=x.bond_dimension() ** 2)
    d.tensors = []
    for a in x.tensors:
        left, _, right = a.shape
        p = a.reshape(left, 2, 2, right)
        v = 2 * np.einsum("aijb,cijd->acibd", p, p.conj(), optimize=True).reshape(
            left**2, 2, right**2
        )
        core = np.zeros((left**2, 4, right**2), dtype=v.dtype)
        core[:, 0, :], core[:, 3, :] = v[:, 0, :], v[:, 1, :]
        d.tensors.append(core)
    return tn.add(d, tdvp.identity(x.n), beta=-1.0)


def balance(x, cap, iterations=2):
    """Symmetric approximate matrix balancing of |X_ij|², with charged rounding.

    W=I-alpha*diag(2**n X²-I). Congruence W X W preserves Hermiticity and
    positivity of an initially positive input prior to the MPO truncations.
    Acceptance uses only the conserved diagonal and the current candidate.
    """
    work = max(6, 2 * cap)
    err = relative_diagonal(x)
    length = tn.norm(err) / tdvp.scaled_length(x.n)
    initial = length
    moved = 0.0
    steps = 0
    for _ in range(iterations):
        if length < 5e-13:
            break
        err = tdvp.cut(err, work)
        proposal = None
        for alpha in (0.25, 0.125):
            w = tn.add(tdvp.identity(x.n), err, beta=-alpha)
            left = tdvp.cut(tdvp.multiply(w, x), work)
            trial = hermitian_round(tdvp.multiply(left, w), cap, normalize=True)
            defect = relative_diagonal(trial)
            end = tn.norm(defect) / tdvp.scaled_length(x.n)
            if end < 0.99 * length:
                proposal = (trial, defect, end)
                break
        if proposal is None:
            break
        moved += tn.distance(x, proposal[0])
        x, err, length = proposal
        steps += 1
    return x, dict(before=initial, after=length, accepted=steps, displacement=moved)
