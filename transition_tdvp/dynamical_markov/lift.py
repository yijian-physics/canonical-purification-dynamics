"""Numerical paired-site lift. This module has no observer or reference imports."""

from copy import deepcopy
from dataclasses import dataclass
from math import ceil
from time import perf_counter as tick

import numpy as np
from factor_tdvp.tangent_solver import tn
from ..local_lift_comparison import core


@dataclass(frozen=True)
class Op:
    kind: str
    j: int
    width: int
    arg: float


def strang(n, V, h):
    """Diagonal half-step, commuting dissipation and XX, diagonal half-step."""
    diagonal = [Op("z", j, 1, h * 0.8 / 2) for j in range(1, n, 2)]
    if V:
        diagonal += [Op("zz", j, 3, h * V / 2) for j in range(1, n - 2, 2)]
    return (
        diagonal
        + [Op("mix", j, 2, -0.5 * np.expm1(-0.3 * h)) for j in range(n - 1)]
        + [Op("xx", j, 2, h) for j in range(n - 1)]
        + diagonal[::-1]
    )


def reconstruct(n, t):
    """Each non-Markovian endpoint is a separate physical finite-channel layer."""
    if t == 0.0:
        return []
    p = -np.expm1(-t)
    ops = []
    for j in range(0, n - 1, 2):
        if p > 0.5:
            ops.append(Op("w", j, 3, 0.0))
        ops.append(Op("mix", j, 3, min(p, 1 - p)))
    return ops


def grid(checkpoints, maxstep):
    """Insert uniform steps independently in each mandatory interval."""
    begin = 0.0
    for end in sorted(set(checkpoints)):
        if end > begin:
            k = ceil((end - begin) / maxstep - 1.0e-12)
            for i in range(1, k + 1):
                yield (end if i == k else begin + (end - begin) * i / k), (end - begin) / k, i == k
        begin = end


def flip(density, j, width):
    """Physical conjugation with X on the two ends of a consecutive support."""
    n = len(density).bit_length() - 1
    perm = np.arange(len(density)) ^ ((1 << (n - 1 - j)) | (1 << (n - j - width)))
    return density[perm[:, None], perm]


def doubled(op):
    """Return U tensor U* with each physical site paired with its reference."""
    n = op.width
    d = 1 << n
    if op.kind in ("z", "zz"):
        a = np.arange(d)
        signs = 1 - 2 * ((a & 1) if n == 1 else ((a >> (n - 1)) ^ (a & 1)))
        u = np.diag(np.exp(-1j * op.arg * signs))
    else:
        x = np.eye(d)[np.arange(d) ^ (1 << (n - 1) | 1)]
        u = x if op.kind == "w" else np.cos(op.arg) * np.eye(d) - 1j * np.sin(op.arg) * x
    # local index i,j pairs are row-major both on input and output
    perm = [a for side in (0, 2 * n) for j in range(n) for a in (side + j, side + n + j)]
    return np.kron(u, u.conj()).reshape((2,) * (4 * n)).transpose(perm).reshape(d * d, d * d)


@dataclass
class DenseGate:
    rotation: np.ndarray
    residual: float = 0.0

    def act(self, block):
        return self.rotation @ block


class Sample:
    """Separate native gate action from block assembly and factorization."""

    def __init__(self, gate):
        self.gate = gate

    def act(self, block):
        t = tick()
        result = self.gate.act(block)
        self.action = tick() - t
        self.block_size = block.size
        self.work = max(
            min(block.shape[0] * 4**k, block.shape[2] * 4 ** (w - k))
            for w in [(block.shape[1].bit_length() - 1) // 2]
            for k in range(w + 1)
        )
        return result


class Lift:
    """Only physical gates and marginals of the numerical root enter an update."""

    def __init__(self, n, w, r, cap):
        if not 3 <= w <= r <= n:
            raise ValueError("invalid widths")
        self.y = tn.vacuum(n)
        self.w, self.r, self.cap = w, r, cap
        self.height = np.zeros(n, dtype=int)
        self.clock = dict(
            fit_s=0.0,
            action_s=0.0,
            compress_s=0.0,
            gates=0,
            fits=0,
            max_bond=1,
            work_bond=1,
            block_elements=1,
            discard=0.0,
            max_unitary_defect=0.0,
            max_width=0,
            max_fit=0,
        )

    def duplicate(self):
        return deepcopy(self)

    def step(self, op):
        j, d, p = op.j, op.width, op.arg
        c = self.clock
        t = tick()
        if op.kind == "mix":
            left, w, off, r = core.geometry(self.y.n, j, d, self.w, self.r)
            a = core.physical_marginal(self.y, off, r)
            b = (1 - p) * a + p * flip(a, j - off, d)
            gate = core.fit(a, b, left - off, w)
            c["fits"] += 1
            c["max_fit"] = max(c["max_fit"], r)
        else:
            left, w = j, d
            gate = DenseGate(doubled(op))
        t1 = tick()
        c["fit_s"] += t1 - t
        g = Sample(gate)
        cut = core.apply(self.y, left, w, g, self.cap)
        t2 = tick()
        c["compress_s"] += t2 - t1 - g.action
        c["action_s"] += g.action
        c["block_elements"] = max(c["block_elements"], g.block_size)
        c["work_bond"] = max(c["work_bond"], g.work)
        c["max_bond"] = max(c["max_bond"], self.y.bond_dimension())
        c["discard"] += cut
        c["gates"] += 1
        c["max_width"] = max(c["max_width"], w)
        self.height[left : left + w] = self.height[left : left + w].max() + 1
        # Compact gates act by identity outside their orthonormal basis.
        a = gate.rotation
        defect = np.linalg.norm(a.conj().T @ a - np.eye(len(a)))
        if hasattr(gate, "basis"):
            b = gate.basis
            defect += np.linalg.norm(b.conj().T @ b - np.eye(b.shape[1]))
        c["max_unitary_defect"] = max(c["max_unitary_defect"], defect)
        return left, w, gate, cut

    def bill(self):
        return dict(self.clock, depth=int(self.height.max()))
