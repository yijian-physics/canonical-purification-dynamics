"""Pinched Sylvester inverse in the same bounded physical tiles as the action."""

from time import perf_counter
import numpy as np
from .tiles import Tiled


class Pinch:
    """Drop pivot coherences in an auxiliary operator, retain them in K.

    The two small eigensystems act on the arms. Only three independent pivot
    tiles are needed for a Hermitian correction. The positive denominator
    floor limits amplification and never changes the original linear system.
    """

    def __init__(self, action, floor=0.05):
        if not isinstance(action, Tiled):
            raise ValueError("pinching requires a bounded two-arm frame")
        if not 0 < floor <= 1:
            raise ValueError("relative floor outside (0, 1]")
        self.a = action
        self.rt = action.R.conj().T
        self.lt = action.L.conj().T
        e, q = np.linalg.eigh([action.fixed(0), action.fixed(3)])
        self.q = np.ascontiguousarray(q)
        self.qh = np.ascontiguousarray(q.conj().transpose(0, 2, 1))
        threshold = floor * np.max(np.abs(e))
        if not np.isfinite(threshold) or threshold <= np.finfo(float).tiny:
            raise ArithmeticError("pinched operator too small")
        self.factors = [
            1 / np.maximum(e[i, :, None] + e[j, None, :], threshold)
            for i, j in ((0, 0), (0, 1), (1, 1))
        ]

    def __call__(self, v):
        a = self.a
        t, w = a.arms(v)
        u = np.empty_like(t)
        r = np.empty_like(w)
        for (i, j), f in zip(((0, 0), (0, 1), (1, 1)), self.factors):
            k = i * 2 + j
            y = a.tile(t[:, k] @ a.R + a.L @ w[:, k])
            h = self.q[i] @ ((self.qh[i] @ y @ self.q[j]) * f) @ self.qh[j]
            c = a.pair(h)
            u[:, k] = c @ self.rt
            r[:, k] = self.lt @ c
            if i != j:
                c = a.pair(h.conj().T)
                u[:, 2] = c @ self.rt
                r[:, 2] = self.lt @ c
        return a.read(u, r)


def solve(action, b, config, *, apply=None, floor=0.05):
    """Right-GMRES on the original signed equation with an approximate inverse.

    A single unrestarted cycle, two orthogonalization passes, and rank-revealing
    small solves. The returned physical-coordinate residual uses a fresh K call.
    On singular systems the solution can differ in null components from MINRES.
    """
    if config.damping or np.iscomplexobj(b):
        raise ValueError("unshifted real systems only")
    if b.shape != (action.f.dimension,) or not np.isfinite(b).all():
        raise ValueError("expected one finite right hand side")
    m = min(len(b), config.iterations)
    if 8 * (2 * m + 1) * len(b) > 96_000_000:
        raise ArithmeticError("GMRES basis workspace")
    tick = perf_counter()
    pc = Pinch(action, floor)
    setup = perf_counter() - tick
    A = apply if apply is not None else action
    norms = float(np.linalg.norm(b))
    tol = config.rtol * norms
    H = np.zeros((m + 1, m))
    Q = np.empty((m + 1, len(b)))
    V = np.empty((m, len(b)))
    g = np.zeros(m + 1)
    g[0] = norms
    Q[0] = b / (norms or 1)
    negative = False
    k = 0
    pc_s = 0.0
    for k in range(1, m + 1 if norms else 1):
        start = perf_counter()
        V[k - 1] = pc(Q[k - 1])
        pc_s += perf_counter() - start
        u = A(V[k - 1])
        initial = np.linalg.norm(u)
        negative |= bool((V[k - 1] @ u) < -1e-12 * initial * np.linalg.norm(V[k - 1]))
        for _ in range(2):
            coeff = Q[:k] @ u
            H[:k, k - 1] += coeff
            u -= coeff @ Q[:k]
        H[k, k - 1] = np.linalg.norm(u)
        small = H[: k + 1, :k]
        x = np.linalg.lstsq(small, g[: k + 1], rcond=1e-13)[0]
        if np.linalg.norm(small @ x - g[: k + 1]) <= tol or H[k, k - 1] <= 1e-14 * initial:
            break
        Q[k] = u / H[k, k - 1]
    v = x @ V[:k] if k else np.zeros_like(b)
    residual = float(np.linalg.norm(A(v) - b))
    return v, dict(
        iterations=k,
        matvecs=k + 1,
        residual=residual,
        relative_residual=residual / (norms or 1),
        source_norm=norms,
        initial_residual=norms,
        converged=residual <= tol,
        negative_curvature=negative,
        solver="pinch_gmres",
        pc_setup=setup,
        pc_s=pc_s,
        basis_bytes=Q.nbytes + V.nbytes,
    )


def sweep(action, b, config):
    """Control: cyclic two-site block updates, minimizing the global residual.

    Take one exact residual line search along each masked gradient. Each
    update costs two full K applications. This tests locality of the
    directions, with no concession for cheap restricted contractions.
    """
    f = action.f
    x = np.zeros_like(b)
    r = b.copy()
    norm = np.linalg.norm(b)
    slices = [slice(lo, hi) for lo, hi in zip(f.offsets, f.offsets[1:]) if lo < hi]
    k = updates = 0
    for k in range(config.iterations // 2):
        if np.linalg.norm(r) <= config.rtol * norm:
            break
        i = k % len(slices)
        part = slices[i if (k // len(slices)) % 2 == 0 else -1 - i]
        d = np.zeros_like(b)
        d[part] = action(r)[part]
        u = action(d)
        if u @ u > 0:
            alpha = (u @ r) / (u @ u)
            r -= alpha * u
            x[part] += alpha * d[part]
        updates += 1
    residual = float(np.linalg.norm(action(x) - b))
    return x, dict(
        iterations=updates,
        matvecs=2 * updates + 1,
        residual=residual,
        relative_residual=residual / (norm or 1),
        converged=residual <= config.rtol * norm,
    )
