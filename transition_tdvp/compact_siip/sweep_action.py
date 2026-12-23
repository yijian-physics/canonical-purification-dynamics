"""Exact two-sweep action of the signed, projected Sylvester operator.

Apply the block lower triangle including the diagonal once. Add the transpose
of its *strict* lower triangle by reversing the contraction. The only moving
environment has indices (bra rank, operator rail, ket rank). The projection
is linear, with no adaptive compression of the Krylov vector.
"""

import numpy as np
from ..projected import _LEFT
from ..pump_scaling.kernels import _real_operator, round_tangent


def _step(e, w, a, r):
    """Advance a closed environment by a local ket, leaving the bra open."""
    l = e.shape[1]
    t = e @ a
    return (w @ t.reshape(l, w.shape[1], r)).reshape(4 * l, -1)


def _back(w, g, r):
    return (w.T @ g.reshape(-1, len(w), r)).reshape(-1, 4 * r)


def _gt(g, d, r):
    return g.reshape(d, r, r).transpose(1, 0, 2).reshape(r, -1)


def _swap(w):
    """Swap physical legs, retaining the operator bond order."""
    return w.reshape(4, -1, w.shape[1] // 4, 4).transpose(3, 1, 2, 0).reshape(w.shape)


class SweepAction:
    """Project twice a self-adjoint action in a real Hermitian tangent frame.

    By default the signed Hermitian root supplies the left multiplication
    operator. Optional left_ops are real local tensors (left, out, in, right)
    in the frame coordinates. Their full contraction must be self-adjoint.
    The cache limit covers stationary tensors. Workspace limits each leading
    temporary in units of complex128, excluding returned vectors and BLAS.
    """

    def __init__(self, space, x, workspace=6_000_000, cache_mib=640, *, left_ops=None):
        f = self.frame = space.frame
        self.space = space
        if f.n != x.n:
            raise ValueError("Mismatched chain lengths")
        self.train_bytes = 0
        self.two = f.width == 2
        r = f.ranks
        if left_ops is None:
            left_ops = _real_operator([np.einsum("asb,ist->aitb", a, _LEFT) for a in x.tensors])
        d = [1] + [a.shape[3] for a in left_ops]
        if (
            len(left_ops) != f.n
            or d[-1] != 1
            or any(
                a.shape != (d[j], 4, 4, d[j + 1]) or not np.isrealobj(a)
                for j, a in enumerate(left_ops)
            )
        ):
            raise ValueError("Expected real left multiplication in the tangent frame")
        self.d = d
        q = [a for a, b in f.shapes]
        self.scratch_bytes = 8 * max(4 * r[j] * max(d[j], d[j + 1]) * r[j + 1] for j in range(f.n))
        if self.scratch_bytes > 16 * workspace:
            raise ArithmeticError("action workspace limit")
        self.workspace = workspace
        self.w = [
            np.ascontiguousarray(w.transpose(1, 3, 0, 2)).reshape(4 * w.shape[-1], -1)
            for w in left_ops
        ]
        self.l = [np.ascontiguousarray(a.real.reshape(-1, a.shape[2])) for a in f.left.tensors]
        self.r = [np.ascontiguousarray(a.real.reshape(len(a), -1)) for a in f.right.tensors]
        self.q = [np.ascontiguousarray(a.real) for a in f.complements]
        self.cache_bytes = sum(a.nbytes for seq in (self.w, self.l, self.r, self.q) for a in seq)
        n = f.n
        self.e = [None] * n
        self.g = [None] * (n + 1)
        self.p = [None] * n
        self.h = [None] * (n + 1)
        self.a = [None] * n
        extra = 1
        for j in range(n):
            if j < len(q):
                extra += d[j] * r[j] ** 2
            if j >= f.width:
                extra += r[j] ** 2 * d[j]
        if self.cache_bytes + 8 * extra > cache_mib * 2**20:
            raise ArithmeticError("action cache limit")
        available = (cache_mib * 2**20 - self.cache_bytes) // 8 - extra

        def put(seq, j, value):
            seq[j] = value
            self.cache_bytes += value.nbytes

        e = np.ones((1, 1))
        for j in range(len(q)):
            put(self.e, j, e)
            if j + 1 == len(q):
                break
            m = self._left(j)
            e = m @ self.l[j]
            size = len(m) * q[j]
            if size <= available:
                put(self.p, j, m @ self.q[j])
                available -= size
        g = np.ones((1, 1))
        put(self.g, n, g)
        for j in reversed(range(f.width, n)):
            w = _swap(self.w[j])
            a = _back(w, self.r[j].reshape(-1, r[j + 1]) @ _gt(g, d[j + 1], r[j + 1]), r[j + 1])
            if self.two and a.size <= available:
                put(
                    self.h,
                    j,
                    a.reshape(r[j], d[j], -1).transpose(1, 0, 2).reshape(-1, 4 * r[j + 1]),
                )
                available -= a.size
            g = (a @ self.r[j].T).reshape(r[j], -1, r[j]).transpose(1, 0, 2).reshape(-1, r[j])
            put(self.g, j, _gt(g, d[j], r[j]) if self.two else g)
        if self.two:
            self.width = []
            for j, m in enumerate(q):
                step = max(
                    4 * r[j] * d[j],
                    4 * r[j] * d[j + 1],
                    4 * r[j + 2] * d[j + 2],
                    4 * r[j + 2] * d[j + 1],
                )
                width = min(m, 2 * workspace // step)
                if m and not width:
                    raise ArithmeticError("action workspace limit")
                self.width.append(width)
                self.scratch_bytes = max(self.scratch_bytes, 8 * width * step)
                if (
                    m
                    and width == m
                    and self.cache_bytes + 8 * m * m * d[j + 1] <= cache_mib * 2**20
                ):
                    put(self.a, j, self._moment(j, slice(None)))

    def _left(self, j):
        # Project onto a left basis and keep the ket's physical leg open.
        r = self.frame.ranks
        e = self.e[j].reshape(r[j], -1, r[j]).transpose(2, 1, 0).reshape(-1, r[j])
        z = _step(e, _swap(self.w[j]), self.l[j].reshape(r[j], -1), r[j + 1])
        return z.reshape(4 * r[j], self.d[j + 1], r[j + 1]).transpose(2, 1, 0).reshape(-1, 4 * r[j])

    def _entry(self, j):
        if self.p[j] is not None:
            return self.p[j]
        return self._left(j) @ self.q[j]

    def _exit(self, j):
        if self.h[j] is not None:
            return self.h[j]
        r = self.frame.ranks
        a = _back(_swap(self.w[j]), self.r[j].reshape(-1, r[j + 1]) @ self.g[j + 1], r[j + 1])
        return a.reshape(r[j], self.d[j], -1).transpose(1, 0, 2).reshape(-1, 4 * r[j + 1])

    def __call__(self, v):
        f = self.frame
        v = self.space.lift(v)
        out = np.zeros_like(v)
        u = [v[i:j].reshape(sh) for sh, i, j in zip(f.shapes, f.offsets, f.offsets[1:])]
        y = [out[i:j].reshape(sh) for sh, i, j in zip(f.shapes, f.offsets, f.offsets[1:])]
        (self._two if self.two else self._one)(u, y)
        out *= 2
        return out

    def _one(self, u, y):
        r = self.frame.ranks
        h = None
        for j, x in enumerate(u):
            t = self.e[j] @ (self.q[j] @ x).reshape(r[j], -1)
            if h is not None:
                t += h @ self.r[j]
            a = (self.w[j] @ t.reshape(r[j], -1, r[j + 1])).reshape(4 * r[j], -1)
            if j + 1 < len(u):
                h = (self.l[j].T @ a).reshape(-1, r[j + 1])
            y[j][:] = (self.q[j].T @ a) @ self.g[j + 1]
        h = None
        for j in reversed(range(len(u))):
            if h is not None:
                y[j] += self._entry(j).T @ h
            if j:
                a = self.q[j] @ (u[j] @ self.g[j + 1].T)
                if h is not None:
                    a += self.l[j] @ h.reshape(r[j + 1], -1)
                h = _back(self.w[j], a, r[j + 1]) @ self.r[j].T

    def finish(self, v, cap):
        return round_tangent(self.space, v, cap, return_info=True)

    def _moment(self, j, region):
        r = self.frame.ranks
        b = self.q[j][:, region]
        m = b.shape[1]
        tile = _step(self.e[j], self.w[j], b.reshape(r[j], -1), m)
        return (
            (self.q[j].T @ tile)
            .reshape(self.q[j].shape[1], -1, m)
            .transpose(0, 2, 1)
            .reshape(self.q[j].shape[1], -1)
        )

    def _two(self, u, y):
        r = self.frame.ranks
        h = None
        for j, x in enumerate(u):
            # Diagonal block via its two physical sites, column tiled.
            if len(x):
                k = self.width[j]
                for start in range(0, len(x), k):
                    sl = slice(start, start + k)
                    c = self.a[j]
                    if c is None:
                        c = self._moment(j, sl)
                    b = x[sl].reshape(-1, r[j + 2]) @ self.g[j + 2]
                    y[j] += c @ _back(_swap(self.w[j + 1]), b, r[j + 2])
                    del b, c
            if j:
                t = self._entry(j - 1) @ u[j - 1]
                if h is not None:
                    t += h @ self.r[j]
                a = (self.w[j] @ t.reshape(r[j], -1, r[j + 1])).reshape(4 * r[j], -1)
                if j + 1 < len(u):
                    h = (self.l[j].T @ a).reshape(-1, r[j + 1])
                y[j] += (self.q[j].T @ a) @ self._exit(j + 1)
        h = None
        for j in reversed(range(1, len(u))):
            a = self.q[j] @ (u[j] @ self._exit(j + 1).T)
            if h is not None:
                a += self.l[j] @ h.reshape(r[j + 1], -1)
            t = _back(self.w[j], a, r[j + 1])
            y[j - 1] += self._entry(j - 1).T @ t
            if j > 1:
                h = t @ self.r[j].T
