"""Opt-in proper block diagnostic. No physical labels, diagnostics or targets."""

from time import perf_counter
import numpy as np
from ...compact_siip import site, adaptive, rank_tail
from ...pump_scaling.kernels import _pauli
from ...projected import _COORDS

norm = np.linalg.norm


def adj(t):
    return t.swapaxes(-1, -2).conj()


class Edge:
    """Snapshot every core used in a prefix to make gauge invalidation explicit."""

    def __init__(self):
        self.cores = []
        self.env = [site.UNIT]

    def get(self, q):
        count = 0
        for a, b in zip(q, self.cores):
            if not np.array_equal(a, b):
                break
            count += 1
        self.cores = self.cores[:count] + [a.copy() for a in q[count:]]
        self.env = self.env[: count + 1]
        for core in q[count:]:
            self.env.append(site.advance(self.env[-1], core))
        return self.env[-1], count

    @property
    def size(self):
        return sum(a.nbytes for a in self.cores + self.env)


def basis(w):
    # Pauli product rows and paired matrix elements in physical order.
    d = 2**w
    g = site.kron([_COORDS] * w)
    return (
        g.reshape(4**w, *([2] * (2 * w)))
        .transpose(0, *range(1, 2 * w, 2), *range(2, 2 * w + 1, 2))
        .reshape(d * d, d * d)
    )


def gather(q, P):
    a = q[0]
    for b in q[1:]:
        a = (a.reshape(-1, len(b)) @ b.reshape(len(b), -1)).reshape(len(a), -1, b.shape[-1])
    n, p, m = a.shape
    d = 2 ** len(q)
    return (a.transpose(0, 2, 1).reshape(-1, p) @ P).reshape(n, m, d, d)


def emit(t, P, w):
    n, m, d, _ = t.shape
    x = (t.reshape(-1, d * d) @ P.conj().T).reshape(n, m, d * d).transpose(0, 2, 1)
    assert norm(x.imag) < 1.0e-10
    a = x.real.copy()
    a /= norm(a)
    cuts = 0.0
    cores = []
    work = 0
    for _ in range(w - 1):
        u, s, v = np.linalg.svd(a.reshape(4 * len(a), -1), full_matrices=False)
        work = max(work, len(s))
        k = min(80, max(1, int(np.count_nonzero(np.cumsum(s[::-1] ** 2) > 1.0e-10 / (w - 1)))))
        cuts += s[k:] @ s[k:]
        cores.append(u[:, :k].reshape(-1, 4, k))
        a = (s[:k, None] * v[:k]).reshape(k, -1, m)
    length = norm(a)
    cores.append(a.reshape(len(a), 4, m) / length)
    return cores, np.hypot(np.sqrt(cuts), 1 - length), work


class Action:
    """Factor the stationary part once. Neither a basis matrix nor a Hessian is formed."""

    def __init__(self, L, R, X, cache=True):
        self.L, self.R, self.X = L, R, X
        self.factor = self.form() if cache else None
        self.calls = 0

    def form(self):
        # [a,e,i] x [d,k] from sum_c L[a,c,d] X[c,e,i,k]
        n, m, h, _ = self.X.shape
        g = self.L.transpose(0, 2, 1).reshape(n * n, n) @ self.X.reshape(n, -1)
        return g.reshape(n, n, m, h, h).transpose(0, 2, 3, 1, 4).reshape(n * m * h, n * h)

    def apply(self, Y):
        self.calls += 1
        n, m, h, _ = Y.shape
        f = self.factor if self.factor is not None else self.form()
        tmp = f @ Y.transpose(0, 2, 1, 3).reshape(n * h, m * h)
        tmp = tmp.reshape(n, m, h, m, h).transpose(0, 2, 4, 1, 3)
        a = tmp.reshape(n * h * h, m * m) @ self.R.reshape(m, m * m).T
        a = a.reshape(n, h, h, m).transpose(0, 3, 1, 2)
        return a + adj(a)

    def jacobi(self):
        a = np.einsum("aca,beb,ceii->abi", self.L, self.R, self.X, optimize=True).real
        d = a[..., None] + a[..., None, :]
        return 1 / np.maximum(d, max(1e-12, 1e-4 * abs(d).max()))

    @property
    def size(self):
        return self.factor.nbytes if self.factor is not None else 0


def inner(a, b):
    return float(np.vdot(a, b).real)


def cg(A, b, jacobi, deadline, maxiter):
    pre = A.jacobi() if jacobi else 1.0
    x = np.zeros_like(b)
    r = b
    initial = norm(b)
    p = pre * r
    c = inner(p, r)
    stop = "limit"
    done = 0
    for k in range(maxiter):
        if perf_counter() > deadline:
            raise TimeoutError()
        ap = A.apply(p)
        den = inner(p, ap)
        if den <= 0:
            stop = "curvature"
            break
        x += c / den * p
        r = r - (c / den) * ap
        done += 1
        if norm(r) <= 0.0005 * initial:
            stop = "tolerance"
            break
        z = pre * r
        g = inner(r, z)
        p = z + (g / c) * p
        c = g
    return x, dict(
        iterations=done, stop=stop, relative=norm(r) / max(initial, 1.0e-30), update=norm(x)
    )


class Block:
    def __init__(self, y, *, width=None, cache=True, edges=True, jacobi=True, steps=3, iters=25):
        self.width = width
        self.cache = cache
        self.edges = edges
        self.left, self.right = Edge(), Edge()
        self.jacobi = jacobi
        self.steps = steps
        self.iters = iters
        z, self.shift, _, _ = rank_tail.compress(adaptive.tt(y), 64, 2.0e-4, 4)
        self.state, _ = _pauli(z)
        self.state.move_center(0)
        self.state.move_center(len(y) - 1)

    def update(self, op, p, deadline):
        tick = perf_counter()
        n = self.state.n
        j = min(op)
        d = max(op) - j + 1
        w = self.width or d
        if not d <= w <= 4 or w >= n or not 0 < p <= 1:
            raise ValueError("Improper block or probability")
        l = min(n - w, max(0, j - (w - d) // 2))
        self.state.move_center(l)
        q = self.state.tensors
        if not self.edges:
            self.left, self.right = Edge(), Edge()
        L, lc = self.left.get(q[:l])
        R, rc = self.right.get(site.flip(q[l + w :]))
        P = basis(w)
        X = gather(q[l : l + w], P)
        U = site.kron([op.get(i, np.eye(2)) for i in range(l, l + w)])
        if norm(U @ U.conj().T - np.eye(len(U))) > 1.0e-10:
            raise ValueError("Expected a unitary")
        A = Action(L, R, X)
        b = A.apply(X) / 2
        b = (1 - p) * b + p * (U @ b @ adj(U))
        scale = norm(b)
        Z = np.sqrt(1 - p) * X + np.sqrt(p) * (U @ X @ adj(U))
        Z /= norm(Z)
        setup = perf_counter() - tick
        del A
        tick = perf_counter()
        details = []
        work = 1
        for _ in range(self.steps):
            A = Action(L, R, Z, self.cache)
            r = b - 0.5 * A.apply(Z)
            rel = norm(r) / scale
            if rel < 1e-6:
                work += A.calls
                break
            delta, stats = cg(A, r, self.jacobi, deadline, self.iters)
            details.append(dict(**stats, projected=rel, cache=A.size))
            work += A.calls
            Z = Z + delta
        post = norm(0.5 * Action(L, R, Z).apply(Z) - b) / scale
        solve = perf_counter() - tick
        tick = perf_counter()
        blocks, cut, rank = emit(Z, P, w)
        q[l : l + w] = blocks
        self.state.center = l + w - 1
        post_z = gather(blocks, P)
        after = norm(0.5 * Action(L, R, post_z).apply(post_z) - b) / scale
        path = site.physical(q)
        data = dict(
            left=l,
            width=w,
            dim=X.size,
            shape=X.shape,
            setup=setup,
            krylov=solve,
            split=perf_counter() - tick,
            edge_hits=lc + rc,
            edge_bytes=self.left.size + self.right.size,
            edge_sites=n - w,
            details=details,
            matvecs=work + 2,
            post=post,
            normalized=after,
            cut=cut,
            rank=max(z.shape[-1] for z in q),
            work_bond=rank,
        )
        return path, data
