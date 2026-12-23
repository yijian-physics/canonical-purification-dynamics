"""Physical channel adapters. No access to reference or score information."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.linalg import expm
from ...local_lift_comparison import core, pump, spin
from ...swssb_tables import ABSORB, SCRAMBLE


@dataclass(frozen=True)
class Term:
    kind: str
    j: int
    d: int
    rate: float
    h: float

    def apply(self, rho, offset):
        if self.kind == "gain":
            return pump.apply_channel(rho, offset, pump.Jump(self.j, self.d, self.rate), self.h)
        width = len(rho).bit_length() - 1
        if self.kind == "dephase":
            return spin.channel(self.h, (self.j, self.d, self.rate), width)(rho, offset)
        assert self.kind == "triple"
        return reset(rho, self.j - offset, self.h)


def sequence(case, h):
    if case.family == "pump":
        return [
            Term("gain", jump.start, jump.width, jump.rate, h * frac)
            for jump, frac in pump.schedule(case.n, case.gamma, order="sites-first")
        ]
    if case.family == "S120":
        terms = sorted(spin.terms(case.n, case.gamma), key=lambda t: (t[1], t[0]))
        return [Term("dephase", j, d, r, h) for j, d, r in terms]
    if case.family != "SWSSB":
        raise ValueError("unknown family")
    sites = list(range(case.n))
    return [
        Term("triple", j, 3, 1.0, h * (1.0 if j == case.n - 1 else 0.5))
        for j in sites + sites[-2::-1]
    ]


@lru_cache(maxsize=32)
def transition(h):
    a = 0.2 * np.kron(ABSORB, np.eye(2)) + 0.8 * SCRAMBLE
    return expm(h * (a - np.eye(8)))


def reset(rho, skip, h):
    """Finite reset channel, including no-event coherences on the active triple."""
    n = len(rho).bit_length() - 1
    right = n - skip - 3
    if min(skip, right) < 0:
        raise ValueError("triple outside marginal")
    sh = (1 << skip, 8, 1 << right) * 2
    old = rho.reshape(sh)
    idx = np.arange(8)
    out = np.exp(-h) * old
    col = old[:, idx, :, :, idx, :]
    out[:, idx, :, :, idx, :] = np.tensordot(transition(h), col, axes=1)
    return out.reshape(rho.shape)


class PairedSwap:
    """Exact permutation |aa',bb'> -> |bb',aa'>, a unitary on paired sites."""

    @staticmethod
    def act(block):
        return block.reshape(len(block), 4, 4, -1).swapaxes(1, 2).reshape(block.shape)


def route(n, term):
    """Bring both sides of the periodic seam together in their cyclic order."""
    if term.j + term.d <= n:
        return [], term
    if term.kind != "triple":
        raise ValueError("unroutable support")
    swaps = [j for k in range(2) for j in range(n - 3 + k, k - 1, -1)]
    return swaps, Term(term.kind, term.j - (n - 2), term.d, term.rate, term.h)


def dispatch(solver, term, cap):
    """Apply one unitary, accounting for routing and normalization on each split."""
    swap, local = route(solver.y.n, term)
    cut = 0.0
    for j in swap:
        cut += core.apply(solver.y, j, 2, PairedSwap(), cap)
    left, w, gate, discard = solver.update(local.j, local.d, local.apply)
    for j in reversed(swap):
        cut += core.apply(solver.y, j, 2, PairedSwap(), cap)
    return dict(route_swaps=2 * len(swap), route_cut=cut, w=w, left=left, cut=discard)


class Original:
    """Connected original marginal polar prescription, fit to the current state."""

    def __init__(self, y, w, r, cap):
        self.y = y
        self.w, self.r, self.cap = w, r, cap
        self.defect = 0.0
        self.rank = 0

    def update(self, j, d, channel):
        left, w, off, r = core.geometry(self.y.n, j, d, self.w, self.r)
        rho = core.physical_marginal(self.y, off, r)
        gate = core.fit(rho, channel(rho, off), left - off, w)
        k = len(gate.rotation)
        defect = sum(
            np.linalg.norm(a.conj().T @ a - np.eye(k)) for a in (gate.rotation, gate.basis)
        )
        if not defect < 1e-8:
            raise ArithmeticError("unitarity")
        self.rank = max(self.rank, k)
        self.defect = max(self.defect, defect)
        cut = core.apply(self.y, left, w, gate, self.cap)
        return left, w, gate, cut

    def bill(self):
        return dict(
            max_fit=self.r,
            max_width=self.w,
            max_unitary_defect=self.defect,
            max_gate_rank=self.rank,
        )
