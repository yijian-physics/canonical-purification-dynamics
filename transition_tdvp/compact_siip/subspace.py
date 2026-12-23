"""Local algebra and numerical defect selection in an orthonormal two-site frame."""

import numpy as np
from ..projected import _COORDS as P
from ..pump_scaling.kernels import _pauli


def commuting(x, rails, tol=3e-12):
    """Discover mutually commuting local supports and test each generator rail.

    Columns in Pauli space are the two orthonormal rank-one projectors in
    the inferred eigenbasis. Axes and phases can vary freely between sites.
    Reject any unresolved coherence. This sufficient test can reject a
    globally invariant space when cancellations require multiple rails.
    """
    y, real = _pauli(x)
    if not real:
        return
    axes, ops, state = [], [], []
    for a, w in zip(y.tensors, rails.cores):
        row = a[:, 1:, :].transpose(1, 0, 2).reshape(3, -1)
        direction = row[:, np.argmax(np.linalg.norm(row, axis=0))]
        size = np.linalg.norm(direction)
        # Prefer a generator axis when it is informative: near-null
        # gauge columns can magnify roundoff in an invariant support.
        rows = np.einsum("apib,i->pab", w[:, 1:], P[0]).real.reshape(3, -1)
        test = rows[:, np.argmax(np.linalg.norm(rows, axis=0))]
        if np.linalg.norm(test) > tol * np.linalg.norm(w):
            direction = test
            size = np.linalg.norm(direction)
        if size < tol * np.linalg.norm(a):
            return
        d = direction / size
        q = np.column_stack((np.r_[1.0, d], np.r_[1.0, -d])) / np.sqrt(2)
        c = q.T @ a
        if np.linalg.norm(q @ c - a) > 1.0e-9 * np.linalg.norm(a):
            return
        # Generator is already in Pauli coordinates on its output.
        t = np.einsum("apib,id->apdb", w, P.T @ q)
        g = np.einsum("pc,apdb->acdb", q, t)
        if np.linalg.norm(t - np.einsum("pc,acdb->apdb", q, g.real)) > tol * np.linalg.norm(w):
            return
        axes.append(q)
        ops.append(g.real.copy())
        state.append(c)
    # Eliminate redundant generator rails with an orthogonal sweep.
    for i in reversed(range(1, len(ops))):
        op = ops[i]
        q, r = np.linalg.qr(op.reshape(len(op), -1).T)
        ops[i] = q.T.reshape(-1, *op.shape[1:])
        ops[i - 1] = ops[i - 1] @ r.T
    for i in range(len(ops) - 1):
        op = ops[i]
        u, s, v = np.linalg.svd(op.reshape(-1, op.shape[-1]), full_matrices=False)
        k = max(1, int(np.sum(s > 5e-15 * s[0])))
        ops[i] = u[:, :k].reshape(*op.shape[:3], k)
        ops[i + 1] = np.tensordot(s[:k, None] * v[:k], ops[i + 1], axes=(1, 0))
    return axes, ops, state


def _site(env, a, b):
    # Multiply the rails independently, then fold the matching physical index.
    p, left, other = env.shape
    return np.stack(
        [
            ((env @ u).transpose(0, 2, 1) @ v).transpose(0, 2, 1)
            for v, u in zip(a.transpose(1, 0, 2), b.transpose(1, 0, 2))
        ],
        axis=1,
    )


def _square(env, a, g):
    p, w, l, _ = env.shape
    r = a.shape[-1]
    b = _site(env.reshape(p * w, l, l), a, a).reshape(p, w, 2, r, r)
    return np.tensordot(b, g, axes=((1, 2), (0, 2))).transpose(0, 3, 4, 1, 2)


def _project(left, right, Q, site, closed=False):
    n = len(left)
    suffix = np.ones((1, 1, 1)) if site.mode == "action" else np.ones((1, 1, 1, 1))
    cache = [None] * n
    for j in reversed(range(1, n)):
        tile = site(j, suffix, True)
        cache[j] = suffix if closed else tile.swapaxes(0, 1).reshape(2 * len(suffix), -1)
        if j > 1:
            suffix = np.tensordot(right[j], tile, axes=((1, 2), (1, 0)))
    env = np.ones((1,) * (tile.ndim - 1))
    del tile, suffix
    out = []
    for j, q in enumerate(Q):
        a = site(j, env, False)
        m = a.reshape(len(q), -1)
        rhs = cache[j + 1]
        if closed:
            rhs = site(j + 1, rhs, True).swapaxes(0, 1).reshape(2 * len(rhs), -1)
        out.append(((q.T @ m) @ rhs.T).ravel())
        del rhs
        cache[j + 1] = None
        if j + 2 < n:
            env = (left[j].reshape(len(q), -1).T @ m).reshape(-1, *a.shape[2:])
        del a, m
    return np.concatenate(out)


class CommutingAction:
    """Exact compression of all local physical legs, including the tangent.

    The unrestricted retained tangent orthogonal to this algebra decouples
    from the source and the restricted operator by self-adjointness.
    """

    def __init__(self, z, data, budget):
        axes, ops, y = data
        f = z.frame
        self.left = [q.T @ a.real for q, a in zip(axes, f.left.tensors)]
        self.right = [q.T @ a.real for q, a in zip(axes, f.right.tensors)]
        self.Q = []
        self.parts = []
        self.y = y
        self.ops = ops
        self.shapes = []
        self.offsets = [0]
        for j, q in enumerate(f.complements):
            row = 2 * f.ranks[j]
            if j == f.n - 2:
                u = np.eye(row)
            else:
                a = self.left[j].reshape(row, -1)
                if np.linalg.norm(a.T @ a - np.eye(a.shape[1])) > 1.0e-9:
                    raise ValueError("leaky left frame")
                u = np.linalg.qr(a, mode="complete")[0][:, a.shape[1] :]
            self.Q.append(u)
            p = (axes[j] @ u.reshape(f.ranks[j], 2, -1)).reshape(len(q), -1)
            self.parts.append((q.real.T @ p, axes[j + 1]))
            shape = (u.shape[1], 2 * f.ranks[j + 2])
            self.shapes.append(shape)
            self.offsets.append(self.offsets[-1] + np.prod(shape))
        self.dimension = int(self.offsets[-1])
        # Three-state insertion train, with a fixed left factor Q.
        d = (
            [(1, 0, 0)]
            + [
                (
                    f.ranks[k] if k <= f.n - 2 else 0,
                    self.shapes[k - 1][0],
                    f.ranks[k] if k >= 2 else 0,
                )
                for k in range(1, f.n)
            ]
            + [(0, 0, 1)]
        )
        self.train = []
        self.views = []
        for j in range(f.n):
            l, m, r = d[j]
            h, i, k = d[j + 1]
            a = np.zeros((l + m + r, 2, h + i + k))
            if h:
                a[:l, :, :h] = self.left[j]
            if r:
                a[-r:, :, -k:] = self.right[j]
            if j < f.n - 1:
                a[:l, :, h : h + i] = self.Q[j].reshape(l, 2, i)
            if j:
                self.views.append(a[l : l + m, :, h + i :])
            self.train.append(a)
        self.full = f.dimension
        self.storage = 8 * sum(a.size for a in self.train)
        self.source_cache = sum(
            16 * len(a) * len(a) * a.shape[2] * len(g) for a, g in zip(y[1:], ops[1:])
        )
        self.action_cache = sum(
            16 * len(a) * len(b) * a.shape[2] for a, b in zip(y[1:], self.train[1:])
        )
        self.scratch = max(
            16 * max(a.shape[2], len(a)) ** 3 * max(g.shape[0], g.shape[3], 4)
            for a, g in zip(y, ops)
        )
        self.closed = self.source_cache + 5 * self.scratch > budget
        if self.closed:
            self.source_cache = 8 * sum(
                a.shape[2] ** 3 * g.shape[3] for a, g in zip(y[1:], ops[1:])
            )
        if self.scratch > budget or self.source_cache + 5 * self.scratch > 900_000_000:
            raise ArithmeticError("local contraction workspace limit")

    def lift(self, v):
        blocks = []
        for j, (l, r) in enumerate(self.parts):
            b = v[self.offsets[j] : self.offsets[j + 1]].reshape(self.shapes[j])
            b = (l @ b).reshape(len(l), 2, self.shapes[j][1] // 2)
            blocks.append((r @ b).ravel())
        return np.concatenate(blocks)

    def source(self):
        def site(j, e, reverse):
            a, g = self.y[j], self.ops[j]
            if reverse:
                a, g = a.transpose(2, 1, 0), g.transpose(3, 1, 2, 0)
            return _square(e, a, g)

        site.mode = "source"
        return _project(self.left, self.right, self.Q, site, self.closed)

    def __call__(self, v):
        for j, a in enumerate(self.views):
            a[:] = v[self.offsets[j] : self.offsets[j + 1]].reshape(a.shape)

        def site(j, e, reverse):
            a, b = self.y[j], self.train[j]
            if reverse:
                a, b = a.transpose(2, 1, 0), b.transpose(2, 1, 0)
            return _site(e, a, b)

        site.mode = "action"
        return 2 * _project(self.left, self.right, self.Q, site)


class Selected:
    """One-site tangent plus selected right innovations on each cut."""

    def __init__(self, f, residual, tol):
        self.blocks = []
        self.ranks = []
        self.full = f.dimension
        self.dimension = 0
        scale = tol * np.linalg.norm(residual) / np.sqrt(f.n - 1)
        for j, (q, d) in enumerate(f.shapes):
            region = slice(f.offsets[j], f.offsets[j + 1])
            m = residual[region].reshape(q, d)
            r = f.right.tensors[j + 1].real.reshape(-1, d)
            # Last block contains variations at the very last site.
            basis = None
            if q and j < f.n - 2 and len(r) < d:
                u = m - (m @ r.T) @ r
                _, s, v = np.linalg.svd(u, full_matrices=False)
                k = np.count_nonzero(s > max(scale, 1e-12 * np.linalg.norm(m)))
                if k + len(r) < d:
                    basis = np.linalg.qr(np.vstack([r, v[:k]]).T)[0]
            columns = basis.shape[1] if basis is not None else d
            part = slice(self.dimension, self.dimension + columns * q)
            self.dimension = part.stop
            self.blocks.append((region, part, q, d, columns, basis))
            self.ranks.append(int(columns - len(r)) if q else 0)

    def lift(self, v):
        out = np.empty(self.full)
        for region, part, q, d, k, b in self.blocks:
            out[region] = v[part] if b is None else (v[part].reshape(q, k) @ b.T).ravel()
        return out

    def read(self, v):
        out = np.empty(self.dimension)
        for region, part, q, d, k, b in self.blocks:
            out[part] = v[region] if b is None else (v[region].reshape(q, d) @ b).ravel()
        return out
