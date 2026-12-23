"""Offline full physical residual of a spatial S-II-P velocity.

This diagnostic never invokes the projected metric, force or observer. It
uses the physical Liouvillian rails and performs no truncation or alignment.
"""

import numpy as np

from ..projected import _COORDS
from .model import generator


def _matrix_core(a):
    return np.einsum("apb,ps->asb", a, _COORDS).reshape(len(a), 2, 2, a.shape[-1])


def _multiply(a, b):
    """Physical matrix product on a single site with paired MPO bonds."""
    block = np.einsum("aikb,ckjd->acijbd", a, b)
    return block.reshape(len(a) * len(b), 4, a.shape[-1] * b.shape[-1])


def relative_residual(y, vs, H, L, *, norms=False):
    """Return ||YV+VY-L(Y²)||_F / ||L(Y²)||_F for unitary string jumps.

    y holds real Pauli cores and vs maps sites to derivative replacement
    cores. V is the sum of all one-insertion trains. The first Liouvillian
    rail propagates the unmodified prefix of Y². One more rail accumulates
    its time derivative by the product rule. A shared thin QR at every cut
    preserves both norms and their difference even for tiny residuals.
    For a zero source, return the absolute residual.
    """
    n = len(y)
    if n < 2 or any(not 0 <= i < n or v.shape != y[i].shape for i, v in vs.items()):
        raise ValueError("expected a chain and matching derivative cores")
    if any(
        np.linalg.norm(a.conj().T @ a - np.eye(2)) > 1.0e-10 for _, op in L for a in op.values()
    ):
        raise ValueError("unitary string jumps required")

    # (orthonormal prefix, generator rail + derivative rail, paired MPO bond)
    env = np.array([[[1.0], [0.0]]])
    for i, w in enumerate(generator(n, H, L)):
        a = _matrix_core(y[i])
        rho = _multiply(a, a)
        propagated = env @ rho.reshape(len(rho), -1)
        propagated = propagated.reshape(len(env), env.shape[1], 4, -1)
        # w indices are (left rail, output index, input index, right rail).
        source = np.einsum("psib,soit->potb", propagated[:, :-1], w, optimize=True)
        derivative = propagated[:, -1]
        if i in vs:
            v = _matrix_core(vs[i])
            drho = _multiply(a, v) + _multiply(v, a)
            derivative += (env[:, 0] @ drho.reshape(len(rho), -1)).reshape(derivative.shape)
        if i < n - 1:
            pair = np.concatenate((source, derivative[:, :, None]), axis=2)
            r = np.linalg.qr(pair.reshape(4 * len(env), -1), mode="r")
            env = r.reshape(len(r), w.shape[-1] + 1, rho.shape[-1])

    rhs = source[:, :, 0]
    residual = np.linalg.norm(derivative - rhs)
    scale = np.linalg.norm(rhs)
    if norms:
        return float(residual), float(scale)
    return float(residual / scale if scale else residual)
