"""Projected Sylvester adapter for ordinary real binary tensor trains.

The generator uses the physical event tables and the two seam terms. Virtual
bonds are plain real coordinates. The tangent contains every two-site variation.
"""
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np

from ..general_offcritical.solver import solve
from ..scalable_siip.ring_fused import project
from ..swssb_tables import ABSORB, SCRAMBLE
from ..swssb_unconditioned.plain_mps import MPS


@dataclass
class Train:
    a: list

    @property
    def n(self):
        return len(self.a)

    @property
    def bond(self):
        return max(c.shape[-1] for c in self.a)

    def mps(self):
        """Expose a normalized left-canonical train to the independent observer."""
        m = MPS(self.n, cap=self.bond)
        m.tensors = list(self.a)
        m.center = self.n - 1
        return m


def scale(x, beta):
    return Train(x.a[:-1] + [beta*x.a[-1]])


def add(x, y, beta=1.0):
    a = [np.concatenate((x.a[0], y.a[0]), axis=2)]
    for u, v in zip(x.a[1:-1], y.a[1:-1]):
        z = np.zeros((len(u) + len(v), u.shape[1], u.shape[-1] + v.shape[-1]))
        z[:len(u), :, :u.shape[-1]] = u
        z[len(u):, :, u.shape[-1]:] = v
        a.append(z)
    return Train(a + [np.concatenate((x.a[-1], beta*y.a[-1]), axis=0)])


def right_qr(x):
    a = list(x.a)
    for j in range(x.n-1, 0, -1):
        l, d, r = a[j].shape
        q, m = np.linalg.qr(a[j].reshape(l, d*r).T)
        a[j], a[j-1] = q.T.reshape(-1, d, r), a[j-1] @ m.T
    return a


def rounded(x, cap, normalize=False):
    """Orthogonal TT-SVD with the discarded norm or normalized displacement."""
    a = right_qr(x)
    loss = 0.
    for j in range(x.n-1):
        l, d, r = a[j].shape
        u, s, vh = np.linalg.svd(a[j].reshape(l*d, r), full_matrices=False)
        k = min(cap, max(1, int((s > 1e-13*s[0]).sum())))
        loss += s[k:] @ s[k:]
        a[j] = u[:, :k].reshape(l, d, k)
        a[j+1] = ((s[:k, None] * vh[:k]) @ a[j+1].reshape(r, -1)).reshape(k, d, -1)
    cut = np.sqrt(loss)
    if normalize:
        retained = np.linalg.norm(a[-1])
        if not np.isfinite(retained) or retained <= 0:
            raise ArithmeticError("invalid root norm")
        total = np.hypot(retained, cut)
        cut = cut/total * np.sqrt(2/(1 + retained/total))
        a[-1] /= retained
    return Train(a), float(cut)


def square(x):
    """sqrt(2^n) x², storing each unordered pair of virtual indices once."""
    a = []
    i = j = np.array([0])
    for b in x.a:
        k, m = np.triu_indices(b.shape[-1])
        u = b[i[:, None], :, k] * b[j[:, None], :, m]
        v = b[i[:, None], :, m] * b[j[:, None], :, k]
        a.append(np.sqrt(2.) * (u + (i != j)[:, None, None]*v).transpose(0, 2, 1))
        i, j = k, m
    return Train(a)


@lru_cache(maxsize=8)
def generator(n, alpha):
    """Sum of translated 3-site generators. Pair each output digit with its input."""
    if n < 3 or not 0 <= alpha <= 1:
        raise ValueError("invalid size or probability")
    local = (1-alpha)*np.kron(ABSORB, np.eye(2)) + alpha*SCRAMBLE - np.eye(8)
    g = local.reshape((2,)*6).transpose(0, 3, 1, 4, 2, 5).reshape(4, 4, 4)
    identity = np.eye(2).ravel()
    core = np.zeros((10, 4, 10))
    core[0, :, 0] = core[9, :, 9] = identity
    core[0, :, 1:5] = core[5:9, :, 9] = np.eye(4)
    core[1:5, :, 5:9] = g
    op = Train([core[:1]] + [core]*(n-2) + [core[:, :, 9:]])
    # Both periodic events include sites 0 and n-1.
    idle = np.eye(4)[:, None, :] * identity[None, :, None]
    for k, order in ((1, (1, 2, 0)), (n-2, (2, 0, 1))):
        a = [np.eye(4)[None]] + [idle]*(n-2) + [np.eye(4)[:, :, None]]
        a[k] = g.transpose(order)
        op = add(op, Train(a))
    return rounded(op, op.bond)[0]


class Frame:
    """B maps a gauge-fixed coordinate vector into the real two-site tangent.

    The input train must be left canonical. As in TangentFrame, split every
    insertion into a fixed left complement Q and a variable second tensor.
    A single workspace is refilled on each Krylov action.
    """
    def __init__(self, x):
        self.x = x
        self.right = right_qr(x)
        self.Q, self.offsets, self.indices = [], [0], []
        n = x.n
        ranks = [1] + [a.shape[2] for a in x.a]
        for i, a in enumerate(x.a[:-1]):
            t = a.reshape(-1, ranks[i+1])
            q = (np.eye(len(t)) if i == n-2 else
                 np.linalg.qr(t, mode="complete")[0][:, ranks[i+1]:])
            self.Q.append(q)
            self.offsets.append(self.offsets[-1] + q.shape[1]*2*ranks[i+2])
            self.indices.append(slice(None))
        self.dimension = self.offsets[-1]
        cuts = []
        for i, k in enumerate(ranks):
            before = k if i <= n-2 else 0
            mid = self.Q[i-1].shape[1] if 0 < i < n else 0
            after = k if i >= 2 else 0
            cuts.append((slice(0, before), slice(before, before+mid),
                         slice(before+mid, before+mid+after)))
        workspace = []
        self.blocks = []
        for i in range(n):
            p, m, d = cuts[i]
            pp, mm, dd = cuts[i+1]
            t = np.zeros((d.stop, 2, dd.stop))
            if pp.stop:
                t[p, :, pp] = x.a[i]
            if i >= 2:
                t[d, :, dd] = self.right[i]
            if i < n-1:
                t[p, :, mm] = self.Q[i].reshape(p.stop, 2, -1)
            if i:
                self.blocks.append((slice(self.offsets[i-1], self.offsets[i]), t[m, :, dd]))
            workspace.append(t)
        self.workspace = Train(workspace)

    def decode(self, v):
        """Return a borrowed Bv train, valid until the next decode."""
        for region, block in self.blocks:
            block[...] = v[region].reshape(block.shape)
        return self.workspace

    def encode(self, y, ops=None):
        """B* diag(ops) y by prefix and suffix contractions."""
        if ops is None:
            ops = [np.ones((1, 2, 1))]*y.n
        tails = [None]*(y.n-1)
        env = np.ones((1, 1, 1))
        for j in range(y.n-1, 0, -1):
            w, a = ops[j], y.a[j]
            tile = np.stack([w[:, s] @ (env @ a[:, s].T) for s in (0, 1)], axis=1)
            tails[j-1] = tile.transpose(2, 3, 1, 0).reshape(tile.shape[2]*tile.shape[3], -1)
            if j > 1:
                r = self.right[j]
                env = (r.transpose(0, 2, 1).reshape(len(r), -1)
                       @ tile.reshape(tile.shape[0]*2, -1)).reshape(len(r), *tile.shape[2:])
        env = np.ones((1, 1, 1))
        out = np.empty(self.dimension)
        for j, q in enumerate(self.Q):
            w, a = ops[j], y.a[j]
            tile = np.stack([w[:, s].T @ (env @ a[:, s]) for s in (0, 1)], axis=1)
            flat = tile.reshape(tile.shape[0]*2, -1)
            if q.shape[1]:
                out[self.offsets[j]:self.offsets[j+1]] = ((q.T @ flat) @ tails[j]).ravel()
            if j < y.n-2:
                u = self.x.a[j].reshape(len(flat), -1)
                env = (u.T @ flat).reshape(u.shape[1], *tile.shape[2:])
        return out


def distant_pair(n, weights):
    """Two-site joint weights separated by independent fair sites."""
    if n < 3:
        raise ValueError("the ring requires at least three sites")
    u, s, vh = np.linalg.svd(weights)
    idle = np.repeat(np.eye(2)[:, None, :], 2, axis=1)/np.sqrt(2.)
    one = np.ones((1, 2, 1))/np.sqrt(2.)
    return Train([u[None]] + [idle]*(n//2-1) + [(s[:, None]*vh)[:, :, None]]
                 + [one]*(n-n//2-1))


def prepare(n, prep):
    if prep == "pair":
        return distant_pair(n, np.sqrt([[.45, .05], [.05, .45]]))
    return Train(MPS(n, 0.5 if prep == "iid" else prep, cap=2).tensors)


class Adapter:
    solve = staticmethod(solve)
    add = staticmethod(add)
    scale = staticmethod(scale)

    def __init__(self, n, alpha=0.8, prep="seeded"):
        self.n, self.alpha, self.prep = n, alpha, prep

    @staticmethod
    def bond(x):
        return x.bond

    @staticmethod
    def distance(x, y):
        return float(np.linalg.norm(right_qr(add(x, y, -1))[0]))

    @staticmethod
    def retract(x, cap):
        return rounded(x, cap, normalize=True)

    def initial(self):
        return self.retract(prepare(self.n, self.prep), 2)[0]

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        start = perf_counter()
        frame = Frame(x)
        scaled = [np.sqrt(2.) * a for a in x.a]
        sq = square(x)
        rho, loss = rounded(sq, work)
        op = generator(x.n, self.alpha)
        b = project(frame, op, rho)
        build = perf_counter() - start

        def action(v):
            return 2*frame.encode(frame.decode(v), scaled)

        tick = perf_counter()
        seed = None if prior is None else frame.encode(prior)
        v, info = self.solve(action, b, initial=seed, config=solver_cfg)
        solve_time = perf_counter() - tick
        radial = frame.encode(x)
        force, cut = rounded(frame.decode(v - (v @ radial)*radial), work)
        return force, dict(info, dimension=frame.dimension, force_cut=cut,
                           source_radius=float(x.n*(1+self.alpha+(1-self.alpha)*np.sqrt(2))*loss),
                           peak_bond=max(sq.bond, op.bond, force.bond),
                           square_bond=sq.bond, generator_bond=op.bond,
                           source_bond=rho.bond, force_bond=force.bond,
                           build_seconds=build, solve_seconds=solve_time,
                           force_seconds=perf_counter()-start)
