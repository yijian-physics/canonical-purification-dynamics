"""Independent signed physical observers, built without any fitted unitary."""

import numpy as np
from scipy.linalg import expm
from ...adaptive_spatial_siip import transfer_runs as tr, transfer_scale as ts, transfer
from ...cmi_loss_lift import s120
from ...loss_siip.spin import pair_initial
from ...swssb_unconditioned.reference import initial
from ...swssb_tables import ABSORB, SCRAMBLE


def root(a):
    values, v = np.linalg.eigh((a + a.conj().T) / 2)
    if values[0] < -1e-11:
        raise ArithmeticError("nonpositive reference")
    return (v * np.sqrt(np.maximum(values, 0.0))) @ v.conj().T


def complement(a):
    """Exact even / odd block diagonalization of complement-invariant densities."""
    k = len(a) // 2
    u, v = a[:k, :k], a[:k, k:][:, ::-1]
    pos, neg = root(u + v), root(u - v)
    diag = (pos + neg) / 2
    off = (pos - neg) / 2
    return np.block([[diag, off[:, ::-1]], [off[::-1], diag[::-1, ::-1]]])


def ring_error(y, target):
    """Distance to a positive diagonal root, including all off-diagonal leakage."""
    word = np.ones((1, 1))
    for a in y:
        word = (word @ a[:, ::3, :].reshape(len(a), -1)).reshape(-1, a.shape[-1])
    word = word.ravel()
    norm = ts.tn.norm(transfer.mpo(y))
    extra = norm**2 - np.vdot(word, word).real
    if extra < -1e-10:
        raise ArithmeticError("negative leakage")
    return np.hypot(np.linalg.norm(word - np.sqrt(target)), np.sqrt(max(0.0, extra)))


class Prefix:
    """Exact product of split maps on the prescribed density, independent of Y."""

    def __init__(self, case):
        self.c = case
        n = case.n
        if case.family == "SWSSB":
            self.p = initial(n, 0.5 if case.prep == "iid" else case.prep)
            self.transition = 0.2 * np.kron(ABSORB, np.eye(2)) + 0.8 * SCRAMBLE
        if case.family == "S120":
            self.rho = (
                pair_initial(n) if case.prep == "pair" else s120.initial(n, case.prep)
            ).copy()
            self.bits = (np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
            if case.t0:
                self.rho = ts.local_channel(n, case.t0, case.gamma)
        if case.family == "pump":
            self.q = (
                ts.pair(n)
                if case.prep == "pair"
                else expm(-case.t0 * (ts.gain(n) + case.gamma * np.eye(n)))
            )
            if n == 6:
                z = tr.legacy.reference(case.family, case.prep, [case.t0])[0]
                self.rho = z @ z

    def advance(self, term):
        n = self.c.n
        j, d, h = term.j, term.d, term.h
        if term.kind == "triple":
            sites = [(j + x) % n for x in range(3)]
            p = np.moveaxis(self.p.reshape((2,) * n), sites, [0, 1, 2])
            p[:] = (expm(h * (self.transition - np.eye(8))) @ p.reshape(8, -1)).reshape(p.shape)
        elif term.kind == "dephase":
            counts = self.bits[:, j : j + d].sum(axis=1)
            self.rho *= np.exp((-2 * h * term.rate) * (counts[:, None] - counts) ** 2)
        elif term.kind == "gain":
            v = np.zeros(n)
            v[j : j + d] = 1 / np.sqrt(d)
            f = np.eye(n) + np.expm1(-term.rate * h / 2) * np.outer(v, v)
            self.q = f @ self.q @ f
            if n == 6:
                # Assemble signed creation strings independently on the full Fock space.
                create = np.array([[0.0, 0.0], [1.0, 0.0]])
                c = 0.0
                for site in range(j, j + d):
                    op = np.ones((1, 1))
                    for i in range(n):
                        op = np.kron(
                            op,
                            np.diag([1.0, -1.0])
                            if i < site
                            else create
                            if i == site
                            else np.eye(2),
                        )
                    c += op / np.sqrt(d)
                a = np.eye(1 << n) + np.expm1(-term.rate * h / 2) * (c.T @ c)
                self.rho = a @ self.rho @ a.T - np.expm1(-term.rate * h) * (c @ self.rho @ c.T)
        else:
            raise ValueError(term.kind)

    def score(self, y):
        if self.c.family == "SWSSB":
            return ring_error(y, self.p), 0.0, 0
        if self.c.family == "S120":
            return np.linalg.norm(transfer._contract(y) - complement(self.rho)), 0.0, 0
        if self.c.n == 6:
            return np.linalg.norm(transfer._contract(y) - root(self.rho)), 0.0, 0
        # No solver input or action is selected from these offline caps.
        for cap in (24, 48, self.c.ref):
            target, r = ts.export_pair(self.q, cap)
            e = ts.distance(transfer.mpo(y), target)
            if abs(e - 0.01) > r + tr.GUARD:
                break
        return e, r, cap


def check_clock(case, states):
    rows = (
        tr.scores(case.family, case.prep, states) if case.n == 6 else tr.scale_scores(case, states)
    )
    for row in rows:
        row.setdefault("radius", 0.0)
    return rows
