"""Sliced contraction order for an orthogonal two-site MPO tangent.

Fuse the edge tensors up to a fixed limit. Leave one paired qubit open.
A contraction streams a single physical index through each arm at a time.
No full-chain operator, tangent basis or Sylvester matrix is materialized.
"""

import numpy as np
from scipy.sparse import csr_matrix

from ..projected import _COORDS as P

ARM = 4


def fits(n):
    return min(n // 2, n - 1 - n // 2) > 0 and max(n // 2, n - 1 - n // 2) <= ARM


def cores(arrays):
    return [np.einsum("lsr,sp->lpr", a.real, P) for a in arrays]


def order(n):
    # Paired interleaved physical indices to simultaneous row/column order.
    return (
        np.arange(4**n)
        .reshape([2] * (2 * n))
        .transpose([*range(0, 2 * n, 2), *range(1, 2 * n, 2)])
        .ravel()
    )


def prefix_op(ws):
    e = np.ones((1, 1, 1))
    for w in ws:
        tmp = np.tensordot(e, w, axes=(2, 0))
        e = tmp.transpose(0, 2, 1, 3, 4).reshape(4 * len(e), 4 * len(e), w.shape[-1])
    perm = order(len(ws))
    return [csr_matrix(a[perm][:, perm]) for a in e.transpose(2, 0, 1)]


class Rails:
    def __init__(self, ws):
        m = len(ws) // 2
        self.left = prefix_op(ws[:m])
        self.right = prefix_op([w.transpose(3, 1, 2, 0) for w in ws[:m:-1]])
        self.w = ws[m]
        self.sites = len(ws)


class Tiled:
    def __init__(self, space, x):
        f = space.frame
        self.f = f
        n = f.n
        if not fits(n) or f.width != 2:
            raise ValueError("outside fixed contraction tiles")
        m = self.m = n // 2
        self.d = 2**m
        self.e = 2 ** (n - 1 - m)
        self.perm = order(m)
        self.rev = (
            np.arange(4 ** (n - 1 - m)).reshape([4] * (n - 1 - m)).T.ravel()[order(n - 1 - m)]
        )
        a, b = cores(f.left.tensors), cores(f.right.tensors)
        q = [
            np.einsum("isj,sp->ipj", c.real.reshape(f.ranks[j], 4, -1), P).reshape(len(c), -1)
            for j, c in enumerate(f.complements)
        ]
        front = [np.ones((1, 1))]
        for v in a[:m]:
            front.append((front[-1] @ v.reshape(len(v), -1)).reshape(-1, v.shape[-1]))
        back = [None] * n + [np.ones((1, 1))]
        for j in range(n - 1, m, -1):
            back[j] = (b[j] @ back[j + 1]).reshape(len(b[j]), -1)
        self.L = np.ascontiguousarray(front[-1][self.perm])
        self.R = np.ascontiguousarray(back[m + 1][:, self.rev])
        self.lp = []
        self.rp = []
        for j in range(n - 1):
            if j < m:
                E = (front[j] @ q[j].reshape(f.ranks[j], -1)).reshape(4 ** (j + 1), q[j].shape[1])
                self.lp.append((E, b[j + 1].reshape(len(b[j + 1]), -1)))
            else:
                T = np.kron(P, back[j + 2])
                self.rp.append((q[j], T, a[j].reshape(-1, a[j].shape[2])))
        # Center the submitted MPO at the pivot without a root export.
        t = np.ones((1, 1))
        for j in range(m):
            c = x.tensors[j]
            t = a[j].reshape(-1, a[j].shape[-1]).conj().T @ (t @ c.reshape(len(c), -1)).reshape(
                -1, c.shape[-1]
            )
        u = np.ones((1, 1))
        for j in range(n - 1, m, -1):
            c = x.tensors[j]
            u = (c @ u).reshape(len(c), -1) @ b[j].reshape(len(b[j]), -1).conj().T
        self.y = (t @ x.tensors[m].reshape(len(t.T), -1)).reshape(len(t), 4, -1) @ u
        self.offsets = f.offsets

    def arms(self, v):
        f = self.f

        def block(j):
            return v[f.offsets[j] : f.offsets[j + 1]].reshape(f.shapes[j])

        A = None
        for j, (E, R) in enumerate(self.lp):
            t = (
                ((E @ block(j)).reshape(len(E), 4, -1).transpose(0, 2, 1) @ P)
                .transpose(0, 2, 1)
                .reshape(len(E), -1)
            )
            if A is not None:
                t += A.reshape(len(E), -1) @ R
            A = t
        B = None
        for j in range(f.n - 2, self.m - 1, -1):
            Q, T, L = self.rp[j - self.m]
            t = (Q @ block(j)) @ T
            if B is not None:
                t += L @ B
            B = t.reshape(f.ranks[j], -1)
        return A.reshape(len(A), 4, -1)[self.perm], B.reshape(len(B), 4, -1)[:, :, self.rev]

    def read(self, A, B):
        f = self.f
        out = np.empty(f.dimension)
        l = np.empty_like(A)
        l[self.perm] = A
        l = l.reshape(len(l), -1)
        for j in reversed(range(self.m)):
            E, R = self.lp[j]
            if E.shape[1]:
                mid = E.conj().T @ l
                out[f.offsets[j] : f.offsets[j + 1]] = (
                    P.conj() @ mid.reshape(len(mid), 4, -1)
                ).real.ravel()
            if j:
                l = (l @ R.conj().T).reshape(len(E) // 4, -1)
        r = np.empty_like(B)
        r[:, :, self.rev] = B
        for j, (Q, T, L) in enumerate(self.rp, self.m):
            r = r.reshape(len(Q), -1)
            if Q.shape[1]:
                out[f.offsets[j] : f.offsets[j + 1]] = (Q.conj().T @ r @ T.conj().T).real.ravel()
            if j + 1 < f.n - 1:
                r = L.conj().T @ r
        return out

    def tile(self, a):
        return (
            a.reshape(self.d, self.d, self.e, self.e)
            .transpose(0, 2, 1, 3)
            .reshape(self.d * self.e, -1)
        )

    def pair(self, a):
        return (
            a.reshape(self.d, self.e, self.d, self.e).transpose(0, 2, 1, 3).reshape(self.d**2, -1)
        )

    def fixed(self, p):
        return self.tile(self.L @ self.y[:, p] @ self.R)

    def __call__(self, v):
        a, b = self.arms(v)
        u = np.zeros_like(a)
        w = np.zeros_like(b)
        for k in range(2):
            for j in range(2):
                t = self.tile(a[:, 2 * k + j] @ self.R + self.L @ b[:, 2 * k + j])
                for i in range(2):
                    c = self.pair(self.fixed(2 * i + k) @ t)
                    u[:, 2 * i + j] += c @ self.R.conj().T
                    w[:, 2 * i + j] += self.L.conj().T @ c
        return 2 * self.read(u, w)

    def source(self, rails, x=None):
        fixed = self.fixed
        if x is not None:
            l = np.ones((1, 1))
            for c in x.tensors[: self.m]:
                l = (l @ c.reshape(len(c), -1)).reshape(-1, c.shape[-1])
            r = np.ones((1, 1))
            for c in x.tensors[: self.m : -1]:
                r = (c @ r).reshape(len(c), -1)
            leftarm = l[self.perm]
            rightarm = r[:, self.rev]

            def fixed(p):
                return self.tile(leftarm @ x.tensors[self.m][:, p] @ rightarm)

        u = np.zeros((len(self.L), 4, len(self.R)), complex)
        v = np.zeros((self.L.shape[1], 4, self.R.shape[1]), complex)
        for h in range(4):
            rho = self.pair(sum(fixed(2 * (h // 2) + k) @ fixed(2 * k + h % 2) for k in range(2)))
            for left, g in enumerate(rails.left):
                if not np.any(rails.w[left, :, h, :]):
                    continue
                tmp = g @ rho
                for right, op in enumerate(rails.right):
                    factors = rails.w[left, :, h, right]
                    if np.any(factors):
                        t = (op @ tmp.T).T
                        l = t @ self.R.conj().T
                        r = self.L.conj().T @ t
                        for j in np.flatnonzero(factors):
                            u[:, j] += factors[j] * l
                            v[:, j] += factors[j] * r
        return self.read(u, v)
