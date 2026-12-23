"""Single-pass soft rank ladder in the real Hermitian gauge."""

import numpy as np
from ..projected import _COORDS
from ..pump_scaling.kernels import _pauli


def compress(x, cap, tol, floor):
    z, _ = _pauli(x)
    z.move_center(0)
    norm = np.linalg.norm(z.tensors[0])
    if not np.isfinite(norm) or norm <= 0:
        raise ArithmeticError("invalid root")
    budget = (norm * tol) ** 2 / max(1, z.n - 1)
    tails = []
    expanded = 0
    for j in range(z.n - 1):
        a = z.tensors[j]
        m = a.reshape(4 * len(a), -1)
        try:
            u, d, v = np.linalg.svd(m, full_matrices=False)
        except np.linalg.LinAlgError:
            from scipy.linalg import svd

            u, d, v = svd(m, lapack_driver="gesvd")
        remain = np.r_[np.cumsum((d[::-1] ** 2))[::-1], 0.0]
        desired = max(1, int(np.flatnonzero(remain <= budget)[0]))
        limit = min(cap, max(1, floor))
        # Retain fewer directions if one nearby smaller rank already
        # satisfies the relaxed tail. Otherwise grow on this cut only.
        while limit < min(cap, desired) and remain[limit] > 2.25 * budget:
            limit = min(cap, 2 * limit)
            expanded += 1
        k = min(limit, desired)
        tails.append(float(remain[k] / norm**2))
        z.tensors[j] = u[:, :k].reshape(len(a), 4, k)
        z.tensors[j + 1] = np.tensordot(d[:k, None] * v[:k], z.tensors[j + 1], axes=(1, 0))
    z.tensors[-1] /= np.linalg.norm(z.tensors[-1])
    z.max_bond, z.center = cap, z.n - 1
    z.tensors = [np.einsum("ps,apb->asb", _COORDS, a) for a in z.tensors]
    q = sum(tails)
    return z, float(np.sqrt(2 * q / (1 + np.sqrt(max(0.0, 1 - q))))), tails, expanded
