"""Finite-chain connected physical-site tangent control with an ambient spectral force.

Only the accepted spatial tensor train is carried between steps. Dense contractions
of that train make this a small-chain control. Both the force and tangent are
recomputed at every Runge–Kutta stage from the trial root.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from scipy.linalg import qr
from factor_tdvp.tangent_solver import tn
from ..coherent import make_s120, make_fermion

PAULI = np.asarray(
    [[1, 0, 0, 1], [0, 1, 1, 0], [0, -1j, 1j, 0], [1, 0, 0, -1]]
) / np.sqrt(2)


def transform(a, local, n):
    data = a.reshape((4,) * n)
    for _ in range(n):
        data = (local @ data.reshape(4, -1)).reshape((4,) * n)
        data = np.moveaxis(data, 0, -1)
    return data.ravel()


def interleave(a, n):
    axes = np.arange(2 * n).reshape(2, n).T.ravel()
    return a.reshape((2,) * (2 * n)).transpose(axes).reshape(-1)


def unpack(a, n):
    axes = np.arange(2 * n).reshape(n, 2).T.ravel()
    return a.reshape((2,) * (2 * n)).transpose(axes).reshape(2**n, -1)


@lru_cache(maxsize=20)
def full_frames(n):
    """Saturated physical-index gauges on both sides of one center tensor."""
    middle = n // 2
    left = [np.eye(4 ** (i + 1)).reshape(4**i, 4, -1) for i in range(middle)]
    right = [
        np.eye(4 ** (n - i)).reshape(-1, 4, 4 ** (n - i - 1))
        for i in range(middle + 1, n)
    ]
    return left, right


def lift_core(core, basis):
    return np.einsum("sp,apb->asb", basis, core, optimize=True)


@dataclass
class Chart:
    cores: list
    complete: bool
    discarded: float

    @classmethod
    def retract(cls, a, n, cap):
        a = (a + a.conj().T) / 2
        a = a / np.linalg.norm(a)
        paired = interleave(a, n)
        if cap >= 4 ** (n // 2):
            left, right = full_frames(n)
            center = n // 2
            # This physical center chart spans the entire finite system.
            return cls(left + [paired.reshape(4**center, 4, -1)] + right, True, 0.0)
        block = transform(paired, PAULI.conj(), n).real
        left_rank = 1
        cores = []
        loss = 0.0
        for i in range(n - 1):
            u, s, vh = np.linalg.svd(
                block.reshape(4 * left_rank, -1), full_matrices=False
            )
            rank = max(1, min(cap, np.count_nonzero(s > 2e-14 * s[0])))
            loss += s[rank:] @ s[rank:]
            cores.append(u[:, :rank].reshape(left_rank, 4, rank))
            left_rank = rank
            block = s[:rank, None] * vh[:rank]
        cores.append(block.reshape(left_rank, 4, 1) / np.linalg.norm(block))
        return cls(cores, False, math.sqrt(loss))

    def coefficients(self):
        n = len(self.cores)
        if self.complete:
            return self.cores[n // 2].reshape(-1)
        a = self.cores[0][0]
        for core in self.cores[1:]:
            a = (a @ core.reshape(core.shape[0], -1)).reshape(-1, core.shape[-1])
        return a.ravel()

    def matrix(self):
        v = self.coefficients()
        if not self.complete:
            v = transform(v, PAULI.T, len(self.cores))
        a = unpack(v, len(self.cores))
        return np.real_if_close(a)

    def mpo(self):
        x = tn.MPS(len(self.cores))
        x.tensors = (
            self.cores if self.complete else [lift_core(c, PAULI.T) for c in self.cores]
        )
        x.max_bond = x.bond_dimension()
        x.center = len(self.cores) // 2 if self.complete else x.n - 1
        return x

    def project(self, a):
        if self.complete:
            return a, 0.0
        n = len(self.cores)
        force = transform(interleave(a, n), PAULI.conj(), n).real
        left = [np.ones((1, 1))]
        right = [None] * (n + 1)
        right[n] = np.ones((1, 1))
        for i in range(n - 2):
            c = self.cores[i]
            left.append((left[-1] @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[-1]))
        suffix = np.ones((1, 1))
        for i in range(n - 1, 1, -1):
            c = self.cores[i]
            # Keep the suffix factor for the next site. Its triangular QR
            # factor changes the linear combinations of the earlier tensor.
            suffix = (c @ suffix).reshape(c.shape[0], -1)
            right[i] = qr(suffix.T, mode="economic")[0].T
        projected = np.zeros_like(force)

        def term(i, span):
            l, r = left[i], right[i + span]
            cube = force.reshape(l.shape[0], 4**span, r.shape[1])
            block = (l.T @ cube.reshape(l.shape[0], -1)).reshape(
                l.shape[1], 4**span, -1
            )
            block = (block @ r.T) @ r
            return (l @ block.reshape(l.shape[1], -1)).ravel()

        for i in range(n - 1):
            projected += term(i, 2)
            if i >= 1:
                projected -= term(i, 1)
        mat = unpack(transform(projected, PAULI.T, n), n)
        return np.real_if_close(mat), float(np.linalg.norm(projected - force))


class FiniteDynamics:
    def __init__(self, model, n, cap, cutoff, scheme="midpoint"):
        if model not in ("s120", "pump") or n < 2 or cap < 1 or not 0 < cutoff < 1:
            raise ValueError("Invalid model, size, bond or relative spectral cutoff")
        self.n = n
        self.cap = cap
        self.cutoff = cutoff
        self.name = model
        if scheme not in ("rk4", "midpoint", "guarded", "symmetric"):
            raise ValueError("Unsupported integrator")
        self.scheme = scheme
        self.basis = "x" if scheme != "midpoint" and model == "s120" else "z"
        self.physical = make_fermion(n) if model == "pump" else make_s120(n)
        occupations = np.array(
            [
                int(i).bit_count() if hasattr(int, "bit_count") else bin(i).count("1")
                for i in range(2**n)
            ]
        )
        labels = occupations if model == "pump" else occupations % 2
        self.sectors = [np.flatnonzero(labels == k) for k in np.unique(labels)]
        self.indices = [np.ix_(v, v) for v in self.sectors]
        self.rhs = self.physical.rhs
        if self.basis == "x":
            spins = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
            features = np.column_stack(
                (spins[:, 0], spins[:, -1], spins[:, :-1] + spins[:, 1:])
            )
            self.energy = np.zeros((len(spins), len(spins)))
            for col in features.T:
                self.energy += 0.5 * (col[:, None] - col) ** 2
            self.rhs = lambda a: -self.energy * a
            self.indices = [np.ix_(np.arange(2**n), np.arange(2**n))]
        self.spin_bases = None
        if self.scheme == "symmetric":
            from .spin_symmetry import isometries

            if self.name != "s120" or self.cap < 4 ** (n // 2):
                raise ValueError(
                    "Symmetry acceleration requires a saturated S120 chart"
                )
            self.spin_bases = isometries(n)
        self.support = None
        if self.name == "pump" and self.scheme == "guarded":
            # Remove only the known empty dark orbital. No evolving modes enter.
            d = 2**n
            indices = np.arange(d)
            annihilation = np.zeros((d, d)) / np.sqrt(n)
            for site in range(n):
                mask = 1 << (n - 1 - site)
                src = indices[(indices & mask) != 0]
                parity = np.array([bin(int(v) >> (n - site)).count("1") for v in src])
                annihilation[src ^ mask, src] = (-1.0) ** (parity + site) / np.sqrt(n)
            projector = annihilation @ annihilation.T
            self.support = []
            for idx in self.indices:
                w, u = np.linalg.eigh(projector[idx])
                self.support.append(u[:, w > 0.5])

    def vacuum(self):
        a = (
            self.physical.initial_density
            if self.basis == "z"
            else np.full((2**self.n, 2**self.n), 2.0 ** (-self.n))
        )
        return Chart.retract(a, self.n, self.cap)

    def opening(self, h):
        """Single Taylor action of the physical generator, followed by its PSD branch."""
        if not 0 < h <= 0.01:
            raise ValueError("Opening must lie in (0, 0.01]")
        term = self.vacuum().matrix()
        density = term.copy()
        # Number sectors may first be populated at order N. Continue beyond N
        # even after the TOTAL norm is below machine precision.
        for j in range(1, 4 * self.n + 16):
            term = self.rhs(term) * h / j
            density += term
            if j > self.n + 4 and np.linalg.norm(term) < 1e-30:
                break
        root = np.zeros_like(density)
        for idx in self.indices:
            p, u = np.linalg.eigh(density[idx])
            root[idx] = (u * np.sqrt(np.maximum(p, 0))) @ u.conj().T
        return self.retract(root)

    def retract(self, a):
        if self.scheme not in ("guarded", "symmetric"):
            return Chart.retract(a, self.n, self.cap)
        a = (a + a.conj().T) / 2
        clean = np.zeros_like(a)
        if self.spin_bases is not None:
            from .spin_symmetry import restrict, expand

            for basis in self.spin_bases:
                w, u = np.linalg.eigh(restrict(a, basis))
                clean += expand((u * np.maximum(w, 0)) @ u.conj().T, basis)
            return Chart.retract(clean, self.n, self.cap)
        for k, idx in enumerate(self.indices):
            b = self.support[k] if self.support is not None else None
            block = a[idx] if b is None else b.conj().T @ a[idx] @ b
            w, u = np.linalg.eigh(block)
            if b is not None:
                u = b @ u
            clean[idx] = (u * np.maximum(w, 0)) @ u.conj().T
        return Chart.retract(clean, self.n, self.cap)

    def force(self, state):
        x = state.matrix()
        if self.spin_bases is not None:
            return self.symmetric_force(x)
        # Use symmetry sectors only when the stored root actually has that symmetry.
        if not state.complete and self.support is None:
            blocks = np.zeros_like(x)
            for idx in self.indices:
                blocks[idx] = x[idx]
            symerr = np.linalg.norm(x - blocks)
        else:
            symerr = 0.0
        indices = (
            self.indices
            if symerr < 3e-13
            else [np.ix_(np.arange(len(x)), np.arange(len(x)))]
        )
        rho = np.zeros_like(x)
        eig = []
        for k, idx in enumerate(indices):
            b = self.support[k] if self.support is not None else None
            projected = x[idx] if b is None else b.conj().T @ x[idx] @ b
            w, u = np.linalg.eigh(projected)
            if b is not None:
                u = b @ u
            eig.append((w, u))
            rho[idx] = (u * (w * w)) @ u.conj().T
        if self.support is not None and not state.complete:
            rho = x @ x
        rhs = self.rhs(rho)
        f = np.zeros_like(x)
        cutoff = self.cutoff * max(np.max(np.abs(w), initial=0.0) for w, _ in eig)
        for idx, (w, u) in zip(indices, eig):
            den = w[:, None] + w
            gain = u.conj().T @ rhs[idx] @ u
            if self.scheme == "guarded":
                # Local relative floor respects different amplitude scales of
                # separate conserved charge sectors near the vacuum.
                floor = self.cutoff * np.max(np.abs(w), initial=0.0)
                gain = np.divide(
                    gain, den, out=np.zeros_like(gain), where=den > max(1e-25, floor)
                )
            else:
                gain = np.divide(
                    gain, den, out=np.zeros_like(gain), where=np.abs(den) > cutoff
                )
            f[idx] = u @ gain @ u.conj().T
        f = (f + f.conj().T) / 2
        f, loss = state.project(f)
        f = f - x * np.vdot(x, f).real
        return f, loss

    def step(self, state, t, h):
        """Explicit midpoint in u=sqrt(t) with two physical-site projections."""
        if self.scheme != "midpoint":
            return self.rk4(state, t, h)
        u = math.sqrt(t)
        delta = h / (math.sqrt(t + h) + u)
        x = state.matrix()
        f1, l1 = self.force(state)
        mid = Chart.retract(x + delta * u * f1, self.n, self.cap)
        f2, l2 = self.force(mid)
        y = Chart.retract(x + 2 * delta * (u + 0.5 * delta) * f2, self.n, self.cap)
        return y, dict(
            projected_out_max=max(l1, l2), tt_loss=max(mid.discarded, y.discarded)
        )

    def rk4(self, state, t, h):
        """Four tangent evaluations in sqrt(t); exact integrating factor for spin."""
        u = math.sqrt(t)
        du = h / (math.sqrt(t + h) + u)
        um = u + du / 2
        hm = (um - u) * (um + u)
        half = self.propagator(hm)
        rest = self.propagator(h - hm)
        whole = half * rest
        x = state.matrix()
        loss = discard = 0.0

        def increment(chart, clock):
            nonlocal loss
            f, removed = self.force(chart)
            loss = max(loss, removed)
            if self.basis == "x":
                f += self.energy * chart.matrix()
            return (2 * clock) * f

        def retract(a):
            nonlocal discard
            z = self.retract(a)
            discard = max(discard, z.discarded)
            return z

        a = increment(state, u)
        b = increment(retract(half * (x + 0.5 * du * a)), um)
        c = increment(retract(half * x + 0.5 * du * b), um)
        d = increment(retract(whole * x + du * rest * c), u + du)
        final = retract(whole * x + du / 6 * (whole * a + 2 * rest * (b + c) + d))
        return final, dict(projected_out_max=loss, tt_loss=discard)

    def propagator(self, h):
        return np.exp(-h * self.energy) if self.basis == "x" else 1.0

    def symmetric_force(self, x):
        from .spin_symmetry import restrict, expand

        factors = []
        rho = np.zeros_like(x)
        for basis in self.spin_bases:
            w, u = np.linalg.eigh(restrict(x, basis))
            rho += expand((u * (w * w)) @ u.conj().T, basis)
            factors.append((w, u))
        rhs = self.rhs(rho)
        f = np.zeros_like(x)
        cutoff = self.cutoff * max(np.max(np.abs(w)) for w, _ in factors)
        for (w, u), basis in zip(factors, self.spin_bases):
            den = w[:, None] + w
            m = u.conj().T @ restrict(rhs, basis) @ u
            m = np.divide(m, den, out=np.zeros_like(m), where=den > max(1e-25, cutoff))
            f += expand(u @ m @ u.conj().T, basis)
        return f - x * np.vdot(x, f).real, 0.0
