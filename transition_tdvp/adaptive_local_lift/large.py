"""Observer-only edge variables. The integrator always sees paired physical spins."""

import numpy as np
from ..dynamical_markov import reference as ref, spatial_reference as sr
from ..dynamical_markov.model import X, Z
from ..adaptive_spatial_siip.crossing_reference import _rot
from ..rank_controlled_siip import reference
from ..rank_controlled_siip.bath.phase import radius
from ..scaling_adaptive_siip import prefix
from .ranked_runs import dense13


def embed(cells):
    out = [sr._copy] * (2 * len(cells) + 1)
    out[0] = sr._copy[:1]
    out[-1] = sr._copy[:, :, :1]
    for i, c in enumerate(cells):
        out[2 * i + 1] = sr._copy * c[:, None, :]
    return out


def physical(n, V, t, k=0, p=0.0):
    if V == 0:
        return sr.prefix_root(n, t, k, 0.0, bool(p)), 0.0
    if n == 13:
        return dense13.target(t, k, p)
    if n <= 11:
        return reference.dense_target(n // 2, t, k, p)
    if n == 17 and 0.04 < t <= 0.2 and not k and not p:
        return reference.target(n, t)
    return prefix.reference(n, t, k, p), radius(n, t)


class Split:
    def __init__(self, n, V):
        self.n = n
        self.V = V
        self.m = n // 2
        self.rhos = [np.diag([1.0, 0, 0, 0]).astype(complex)] * self.m
        self.blocks = [self.rhos[0]] * self.m
        self.times = np.zeros(n - 1)
        self.committed = 0.0
        self.pending = 0.0
        self.last = None
        self.ops = [np.kron(X, np.eye(2)), np.kron(np.eye(2), X)]

    def advance(self, op):
        j, d, x = op.j, op.width, op.arg
        i = j // 2
        if op.kind in ("z", "zz") and self.V:
            zbits = [j] if d == 1 else [j, j + 2]
            # Defer dropping diagonal rotations until the next non-diagonal gate.
            indices = [k for site in zbits for k in (site - 1, site)]
            self.pending += 2 * abs(x) * np.linalg.norm(self.times[indices])
            if self.last is None:
                self.last = embed(self.blocks)
            _rot(self.last, j, j + d - 1, {k: Z for k in zbits}, x)
            return self.last, np.sqrt(2) * self.committed
        self.committed += self.pending
        self.pending = 0.0
        self.last = None
        a = self.rhos[i]
        if op.kind == "mix":
            F = self.ops[j % 2]
            a = (1 - x) * a + x * F @ a @ F
        else:
            F = np.kron(Z, Z) if op.kind == "z" else self.ops[j % 2]
            if op.kind == "xx":
                self.times[j] += abs(x)
            u = np.cos(x) * np.eye(4) - 1j * np.sin(x) * F
            a = u @ a @ u.conj().T
        self.rhos[i] = a
        self.blocks[i] = ref.root(a).reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
        return embed(self.blocks), np.sqrt(2) * self.committed


class Large:
    def __init__(self, n, V):
        self.n, self.V = n, V
        self.split = Split(n, V)

    def begin(self, t, h, phase):
        self.t = t

    def gate(self, y, op, phase):
        if phase == "A":
            target, d = self.split.advance(op)
        else:
            k = op.j // 2
            w = op.kind == "w"
            target, d = physical(self.n, self.V, self.t, k if w else k + 1, float(w))
        self.last = target, d
        return sr.chain_distance(y.tensors, target), d

    def end(self, y, t, phase):
        target, d = self.last if phase == "B" else physical(self.n, self.V, t)
        return sr.chain_distance(y.tensors, target), d, None
