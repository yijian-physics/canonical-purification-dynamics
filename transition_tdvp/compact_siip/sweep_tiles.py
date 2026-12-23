"""Reproject directly in bounded pivot tiles if all outer ranks saturate."""

import numpy as np
from ..general_offcritical.solver import solve as minres
from ..compact_siip.tiles import Tiled


class Pivot:
    def __init__(self, a):
        if not fits(a):
            raise ValueError("unsaturated outer cut")
        self.a = a
        self.L = np.eye(len(a.L)) - a.L @ a.L.conj().T
        self.R = np.eye(a.R.shape[1]) - a.R.conj().T @ a.R
        self.n = a.d * a.e
        self.fixed = [a.fixed(i) for i in (0, 1, 3)]
        self.adj = self.fixed[1].conj().T
        self.s = np.sqrt(2.0)

    def project(self, u):
        a = self.a
        p = a.pair(u)
        return a.tile(p - self.L @ p @ self.R)

    def read(self, v):
        a = self.a
        x, y, z = v.view(complex).reshape(3, self.n, self.n)
        y = y / self.s
        p = np.stack([a.pair(u) for u in (x, y, y.conj().T, z)])
        return a.read((p @ a.R.conj().T).transpose(1, 0, 2), (a.L.conj().T @ p).transpose(1, 0, 2))

    def lift(self, v):
        a = self.a
        u, w = a.arms(v)
        out = np.stack([a.tile(u[:, k] @ a.R + a.L @ w[:, k]) for k in (0, 1, 3)])
        out[1] *= self.s
        return out.view(float).ravel()

    def __call__(self, v):
        A, B, D = self.fixed
        x, y, z = v.view(complex).reshape(3, self.n, self.n)
        y = y / self.s
        u = A @ x + B @ y.conj().T
        r = self.adj @ y + D @ z
        w = A @ y + B @ z + x @ B + y @ D
        return (
            np.stack(
                [
                    self.project(u + u.conj().T),
                    self.s * self.project(w),
                    self.project(r + r.conj().T),
                ]
            )
            .view(float)
            .ravel()
        )


def fits(a):
    if not isinstance(a, Tiled):
        return False
    f = a.f
    return f.ranks[a.m - 1] == 4 ** (a.m - 1) and f.ranks[a.m + 2] == 4 ** (f.n - a.m - 2)


def solve(action, b, config, *, apply=None, count=None):
    """Leave the original physical basis for the Krylov loop only."""
    A = apply if apply is not None else action
    if not fits(action):
        v, log = minres(A, b, config=config)
        log["tiles_used"] = False
        return v, log
    pc = Pivot(action)
    apply_pivot = pc if count is None else lambda v: count(pc, v)
    y, log = minres(apply_pivot, pc.lift(b), config=config)
    v = pc.read(y)
    r = np.linalg.norm(A(v) - b)
    log.update(
        matvecs=log["matvecs"] + 1,
        tiles_used=True,
        residual=r,
        relative_residual=r / (np.linalg.norm(b) or 1),
        converged=r <= config.rtol * np.linalg.norm(b),
    )
    return v, log
