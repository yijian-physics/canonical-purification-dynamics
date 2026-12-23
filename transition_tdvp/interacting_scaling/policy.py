"""Short-memory local lift in a compressed exterior basis."""

import numpy as np
from scipy.linalg import svd
from .pilot import (
    Local as Initial,
    old,
    frame,
    chart,
    CompactGate,
    compress,
    rows,
    embed,
    estimate,
    norm,
    tick,
    Paired,
)


def stable_svd(x):
    try:
        return np.linalg.svd(x, full_matrices=False)
    except np.linalg.LinAlgError:
        if not np.isfinite(x).all():
            raise
        return svd(x, full_matrices=False, lapack_driver="gesvd")


def split(a, l, w, z, p):
    r = z.shape[-1]
    mass = 0.0
    work = 1
    tol = p.cut**2 / max(1, w - 1)
    for i in range(w - 1):
        b = z.reshape(4 * len(z), -1)
        work = max(work, min(b.shape))
        u, s, v = stable_svd(b)
        k = min(p.cap, max(1, int(np.count_nonzero(np.cumsum(s[::-1] ** 2) > tol))))
        a.tensors[l + i] = u[:, :k].reshape(-1, 4, k)
        z = s[:k, None] * v[:k]
        mass += s[k:] @ s[k:]
    length = norm(z)
    if not abs(length**2 + mass - 1) < 1e-8:
        raise ArithmeticError("normalization")
    a.center = l + w - 1
    a.tensors[a.center] = z.reshape(-1, 4, r) / length
    return mass, work, length


def polar(a, b, reg):
    q, r = np.linalg.qr(np.column_stack((a, b)))
    x, y = np.hsplit(r, 2)
    u, _, v = stable_svd(y @ x.T + reg * np.eye(len(r)))
    return CompactGate(q, u @ v, 0.0)


class Local(Initial):
    memory = None

    def __init__(
        self,
        n,
        width=5,
        cap=32,
        cut=4.0e-5,
        m=16,
        eps=7e-5,
        reg=1e-8,
        adapt=True,
        carry=True,
        small=0.00065,
        **kw,
    ):
        super().__init__(n, width, cap, cut, m, eps, reg, **kw)
        self.adapt = adapt
        self.carry = carry
        self.small = small

    def update(self, l, w, g, x, meta):
        ts = tick()
        z = g.act(x)
        defect = old.defect(g)
        lost, work, size = split(self.a, l, w, z, self.p)
        self.work = max(self.work, work)
        self.height[l : l + w] = max(self.height[l : l + w]) + 1
        meta.update(
            left=l,
            width=w,
            rank=self.a.bond_dimension(),
            defect=defect,
            displacement=float(np.hypot(np.sqrt(lost), 1 - size)),
            movement=norm(x - z),
            split=tick() - ts,
        )
        self.history.append(meta)
        self.memory = None
        return l, w, Paired(g, w), lost

    def incoming(self, l, w):
        if self.memory is None:
            return None, 0
        start, k, e, age = self.memory
        if k != w or age >= 5 or l not in (start, start + 1):
            return None, 0
        if l == start:
            return e, age + 1
        left = self.a.tensors[start]
        a = left.reshape(-1, left.shape[-1]).T @ e.reshape(len(left) * 4, -1)
        right = self.a.tensors[l + w - 1]
        b = a.reshape(-1, len(right)) @ right.reshape(len(right), -1)
        return b.reshape(left.shape[-1], 4**w, -1), age + 1

    def channel(self, j, d, K):
        ts = tick()
        # A center shift that changes any cached frame invalidates the message.
        before = self.a.center
        if (
            self.memory is not None
            and self.adapt
            and not self.memory[0] <= j < self.memory[0] + self.memory[1]
        ):
            self.memory = None
        w = self.width
        if self.adapt:
            small = old.block(self.a, j, d)
            c = frame(d)
            kernel = sum(old.lift_basis(k, d) for k in K)
            delta = norm(((c.conj().T @ kernel @ c).real - np.eye(4**d)) @ small)
            if delta < self.small:
                w = min(self.width, max(3, d + 1))
            if delta < self.small / 10:
                w = min(self.width, max(2, d))
        l = old.start(self.n, j, d, w)
        if not l <= self.a.center < l + w:
            self.memory = None
        x = old.block(self.a, l, w)
        a = rows(x, 0, w)
        E, age = self.incoming(l, w)
        meta = dict(canon=tick() - ts)
        ts = tick()
        b, q, omitted = compress(a, self.m, self.eps)
        v = b[None]
        if E is not None and q is not None:
            v = v + (rows(E, 0, w) @ q)[None]
        else:
            age = 0
        z = chart(v, w)
        ops = [embed(k, j - l, w) for k in K]
        t, info = estimate(z, w, ops, 1, 1)
        target = chart(t, w, True)[0]
        g = polar(b, target, self.reg)
        self.peak = max(self.peak, 8 * (a.size * 6 + min(a.shape) ** 2 * 4 + b.size * 42))
        meta.update(
            cols=a.shape[1],
            retained=b.shape[1],
            omitted=omitted,
            gate_rank=len(g.rotation),
            full=b.size >= 4**self.n,
            fit=tick() - ts,
            feedback=dict(accepted=age > 0, age=age),
        )
        result = self.update(l, w, g, x, meta)
        if self.carry and q is not None:
            post = rows(old.block(self.a, l, w), 0, w)
            dx = (target - post @ q) @ q.T
            rate = norm(dx)
            if 2e-7 < rate < 0.01:
                raw = (dx * min(1, 0.003 / rate)).reshape(4**w, len(x), -1).transpose(1, 0, 2)
                self.memory = (l, w, raw, age)
                meta["moment_bytes"] = raw.nbytes
        return result
