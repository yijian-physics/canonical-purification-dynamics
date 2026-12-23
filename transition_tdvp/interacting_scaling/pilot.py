"""Local response in a joint exterior Schmidt frame. No model inputs."""

from time import perf_counter as tick
from copy import deepcopy
import numpy as np
from ..adaptive_local_lift import solver as old
from ..predictor_drift_lift.response import estimate
from ..context_corrected_lift.solver import embed
from ..context_corrected_lift.predict import rows
from ..local_lift_comparison.core import CompactGate
from types import SimpleNamespace
from functools import lru_cache

norm = np.linalg.norm

P = np.eye(4, dtype=complex)
P[1:3, 1:3] = np.array([[1, 1j], [1, -1j]]) / np.sqrt(2)


@lru_cache(maxsize=4)
def frame(w):
    return P if w == 1 else np.kron(frame(w - 1), P)


def chart(x, w, back=False):
    while w:
        k = min(2, w)
        w -= k
        q = frame(k)
        if back:
            q = q.conj().T
        x = (q @ x.reshape(-1, 4**k, x.shape[-1] * 4**w)).reshape(x.shape)
    return x.real.copy() if back else x


class Paired:
    def __init__(self, g, w):
        self.g, self.w = g, w

    def act(self, x):
        # Linear extension, including complex amplitudes in the audit.
        t = chart(x, self.w, True)
        v = chart(-1j * x, self.w, True)
        return chart(self.g.act(t) + 1j * self.g.act(v), self.w)


def fit(a, b, reg):
    q, r = np.linalg.qr(np.column_stack([a, b]))
    X, Y = np.hsplit(r, 2)
    f, s, h = np.linalg.svd(Y @ X.T + reg * np.eye(len(r)))
    return CompactGate(q, f @ h, 0.0)


def compress(x, m, eps):
    if x.shape[1] == 1:
        return x, None, 0.0
    r = x.shape[0] > x.shape[1]
    gram = x.T @ x if r else x @ x.T
    s, u = np.linalg.eigh(gram)
    k = min(m, max(1, int(np.count_nonzero(np.cumsum(np.maximum(0, s)) > eps**2))))
    q = u[:, : -k - 1 : -1]
    y = x @ q if r else q * np.sqrt(np.maximum(s[: -k - 1 : -1], 0))
    return y, q if r else None, float(np.sqrt(max(0.0, norm(x) ** 2 - norm(y) ** 2)))


class Local:
    def __init__(self, n, width=4, cap=48, cut=3e-5, m=24, eps=2e-5, reg=1.0e-9, **kwargs):
        self.n = n
        self.width = min(n - 1, width)
        self.m = m
        self.eps = eps
        self.reg = reg
        self.p = old.Policy(cap=cap, cut=cut)
        self.a = old.tn.vacuum(n)
        self.a.tensors = [x.real.copy() for x in self.a.tensors]
        self.history = []
        self.height = np.zeros(n, int)
        self.work = 1
        self.peak = 0
        self.__dict__.update(kwargs)

    @property
    def y(self):
        return SimpleNamespace(tensors=[P @ x for x in self.a.tensors], center=self.a.center)

    def duplicate(self):
        return deepcopy(self)

    def bill(self):
        return dict(work_bond=self.work, estimated_peak=self.peak, depth=int(max(self.height)))

    def update(self, l, w, g, x, meta):
        ts = tick()
        z = g.act(x)
        defect = old.defect(g)
        lost, work, size = old.split(self.a, l, w, z, self.p)
        self.work = max(work, self.work)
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
        return l, w, Paired(g, w), lost

    def coherent(self, j, d, U):
        ts = tick()
        x = old.block(self.a, j, d)
        meta = dict(canon=tick() - ts)
        g = (frame(d).conj().T @ old.lift_basis(U, d) @ frame(d)).real
        return self.update(j, d, old.DenseGate(g), x, meta)

    def channel(self, j, d, K):
        ts = tick()
        w = self.width
        l = old.start(self.n, j, d, w)
        x = old.block(self.a, l, w)
        a = rows(x, 0, w)
        meta = dict(canon=tick() - ts)
        ts = tick()
        b, _, omitted = compress(a, self.m, self.eps)
        v = b[None]
        z = chart(v, w)
        ops = [embed(k, j - l, w) for k in K]
        t, _ = estimate(z, w, ops, 1, 1)
        g = fit(b, chart(t, w, True)[0], self.reg)
        self.peak = max(self.peak, 8 * (a.size * 4 + min(a.shape) ** 2 * 4 + b.size * 42))
        meta.update(
            cols=a.shape[1],
            retained=b.shape[1],
            omitted=omitted,
            gate_rank=len(g.rotation),
            full=b.size >= 4**self.n,
            fit=tick() - ts,
        )
        return self.update(l, w, g, x, meta)
