"""Offline spin reference, independent of MPO and lift updates.

Use the driven observer's preparation, bit ordering, boundary-clamped windows
and all-sector signed scoring. After preparation only total spin parity is
retained. A bath flip changes two bits, as does the YZY generator, and the
remaining generator is diagonal. Check the supplied gate before restriction.

Radii are empirical allowances from multilayer_scaling/driven.py, tested here
against a full spin calculation. They are not interval-arithmetic certificates.
"""

import numpy as np
from scipy import sparse
from scipy.linalg import eigh, expm

from ..dynamical_markov.reference import entropy
from ..multilayer_scaling import driven
from ..multilayer_scaling.driven import LOSS_RADIUS, ROOT_RADIUS, WIDTHS
from .protocol import gate


def _spectrum(a):
    values, vectors = np.linalg.eigh((a + a.conj().T) / 2)
    p = values[values > 0]
    root = (vectors * np.sqrt(values.clip(min=0))) @ vectors.conj().T
    checks = {
        "trace_error": float(abs(np.trace(a) - 1)),
        "hermiticity": float(np.linalg.norm(a - a.conj().T)),
        "min_eigenvalue": float(values[0]),
        "negative_mass": -float(values[values < 0].sum()),
        "root_residual": float(np.linalg.norm(root @ root - a)),
        "root_hermiticity": float(np.linalg.norm(root - root.conj().T)),
    }
    if (
        not all(np.isfinite(list(checks.values())))
        or checks["negative_mass"] > 1e-12
        or any(
            checks[k] > 1e-11
            for k in ("trace_error", "hermiticity", "root_residual", "root_hermiticity")
        )
    ):
        raise ArithmeticError(checks)
    return root, -float(p @ np.log(p)), checks


def _offsets(n, sites):
    words = np.arange(1 << len(sites))
    return sum(((words >> k) & 1) << (n - 1 - j) for k, j in enumerate(reversed(sites)))


class Observer:
    """Physical density updates on all even spin words, with no bath fusion."""

    score = driven.Observer.score
    _window = driven.Observer._window

    def __init__(self, n, v, t):
        if n not in (9, 11):
            raise ValueError("reference validated for N=9 and 11")
        self.n = n
        self.even, self.rho = driven._initial(n, v, t)
        self.ix = np.ix_(self.even, self.even)
        self.lookup = np.full(2**n, -1)
        self.lookup[self.even] = np.arange(len(self.even))
        self.js = tuple(range(0, n - 2, 2))
        self.flips = {}
        for j in self.js:
            perm = self.lookup[self.even ^ (5 << (n - 3 - j))]
            assert min(perm) >= 0 and np.array_equal(perm[perm], np.arange(len(perm)))
            self.flips[j] = np.ix_(perm, perm)
        self.root, self.h, self.checks = _spectrum(self.rho)

    def _marginal(self, a, keep):
        """Trace the complement in physical spin coordinates, including both marginal parities."""
        outside = sorted(set(range(self.n)) - set(keep))
        words = _offsets(self.n, outside)[:, None] | _offsets(self.n, keep)
        ix = self.lookup[words]
        valid = ix >= 0
        return np.sum(
            a[ix[:, :, None], ix[:, None, :]],
            axis=0,
            where=valid[:, :, None] & valid[:, None, :],
        )

    def _advance(self, b, j, unitary=None):
        """Pair j,j+2 labels the entropy partition, not necessarily the kick support."""
        root, h, checks = (
            (self.root, self.h, self.checks) if b is self.rho else _spectrum(b)
        )
        out = dict(
            change=float(np.linalg.norm(b - self.rho)),
            partition_j=j,
            entropy=h,
            entropy_gain=h - self.h,
            **checks,
        )
        if unitary is not None:
            cov = float(np.linalg.norm(root - unitary @ self.root @ unitary.getH()))
            assert cov < ROOT_RADIUS and abs(h - self.h) < LOSS_RADIUS
            out["root_covariance"] = cov
        pair = {j, j + 2}
        bc = sorted(set(range(self.n)) - pair)
        before = entropy(self._marginal(self.rho, bc)) - self.h
        after = entropy(self._marginal(b, bc)) - h
        for w in WIDTHS:
            left = min(max(0, j - (w - 3) // 2), self.n - w)
            buffer_sites = sorted(set(range(left, left + w)) - pair)
            assert len(buffer_sites) == w - 2
            s0 = entropy(self._window(self.rho, j, w))
            s1 = entropy(self._window(b, j, w))
            i0 = s0 + before - entropy(self._marginal(self.rho, buffer_sites))
            i1 = s1 + after - entropy(self._marginal(b, buffer_sites))
            loss = i0 - i1
            if unitary is None:
                # The two exterior marginal entropies cancel only for a bath on A.
                loss = h - self.h - (s1 - s0)
                gap = abs(loss - (i0 - i1))
                assert gap < LOSS_RADIUS and loss >= -LOSS_RADIUS
                out[f"identity_gap{w}"] = gap
            out[f"L{w}"] = loss
            out[f"e{w}"] = LOSS_RADIUS
            out[f"cmi_before{w}"] = i0
            out[f"cmi_after{w}"] = i1
        self.rho, self.h, self.root, self.checks = b, h, root, checks
        return out

    def bath(self, j, p):
        if j not in self.js or not (0 <= p <= 1):
            raise ValueError("invalid bath")
        b = self.rho if p == 0 else (1 - p) * self.rho + p * self.rho[self.flips[j]]
        out = self._advance(b, j)
        h2 = -sum(x * np.log(x) for x in (p, 1 - p) if x > 0)
        assert out["entropy_gain"] <= h2 + LOSS_RADIUS
        assert all(out[f"L{w}"] <= h2 + LOSS_RADIUS for w in WIDTHS)
        return out

    def kick(self, j, gate):
        """Measure signed pre-minus-post CMI on the fixed central pair."""
        if (
            j not in self.js
            or gate.shape != (8, 8)
            or not np.allclose(gate.conj().T @ gate, np.eye(8), atol=1e-13, rtol=0)
        ):
            raise ValueError("invalid kick")
        words = np.arange(8)
        parity = (words ^ (words >> 1) ^ (words >> 2)) & 1
        if np.any(gate[parity[:, None] != parity]):
            raise ValueError("kick breaks spin parity")
        full = sparse.kron(
            sparse.kron(sparse.eye(2**j), gate),
            sparse.eye(2 ** (self.n - 3 - j)),
            format="csr",
        )
        u = full[self.even][:, self.even]
        b = u @ self.rho @ u.getH()
        return self._advance(b, self.n // 2 - 1, u)


def _pulse(v):
    """Independent exponentials in right-first order."""
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1.0, -1.0])
    a = expm(-1j * np.pi * v / 8 * np.kron(z, np.kron(z, np.eye(2))))
    b = expm(-1j * np.pi / 4 * np.kron(y, np.kron(z, y)))
    return a @ b


def channel_check(v, p=0.5):
    """Five-spin witness for [Ad_U, E] on a density, including the phase quotient."""
    u = np.kron(gate(v), np.eye(4))
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    f = np.kron(np.eye(4), np.kron(x, np.kron(np.eye(2), x)))
    a = np.zeros((32, 32))
    a[0, 0] = 1.0

    def kick(b):
        return u @ b @ u.conj().T

    def bath(b):
        return (1 - p) * b + p * f @ b @ f

    gap = float(np.linalg.norm(kick(bath(a)) - bath(kick(a))))
    assert gap > 1e-10
    return gap


def _dense_spectrum(a):
    # Diagonalize all 512 spin states, including the orthogonal parity complement.
    e, u = eigh((a + a.conj().T) / 2, driver="evr")
    assert e[0] > -1e-12
    p = e[e > 0]
    return (u * np.sqrt(e.clip(min=0))) @ u.conj().T, -float(p @ np.log(p))


def _validate(v):
    """N=9. Physical Taylor preparation, axis flips, full unitaries and four direct entropies."""
    from ..interacting_scaling.physical.direct import segment
    from ..multilayer_scaling.driven_test import conditional_information, full_map

    n, t, p = 9, np.log(2), 0.5
    r = Observer(n, v, t)
    a = np.zeros((2**n, 2**n), complex)
    a[0, 0] = 1
    a = segment(a, v, t)
    y, h = _dense_spectrum(a)
    maxima = {}

    def check(k, x, limit=1.0e-11):
        value = float(abs(x))
        assert value < limit, (k, value)
        maxima[k] = max(maxima.get(k, 0.0), value)

    def compare(b, z):
        delta = b.copy()
        delta[r.ix] -= r.rho
        check("density", np.linalg.norm(delta))
        delta[r.ix] = 0.0
        check("outside_even", np.linalg.norm(delta), 1.0e-13)
        gap = z.copy()
        gap[r.ix] -= r.root
        check("root", np.linalg.norm(gap), ROOT_RADIUS)
        for k, x in r.checks.items():
            if k != "min_eigenvalue":
                check(k, x)

    compare(a, y)
    pulse = _pulse(v)
    check("gate", np.linalg.norm(pulse - gate(v)), 1.0e-13)
    changes = []
    for layer in range(5):
        moves = [(False, j) for j in range(0, n - 2, 2)]
        if layer < 4:
            moves.append((True, 2 * layer))
        sweep = []
        for is_kick, j in moves:
            if is_kick:
                u = np.kron(np.eye(2**j), np.kron(pulse, np.eye(2 ** (n - 3 - j))))
                b = u @ a @ u.conj().T
                out = r.kick(j, gate(v))
                pos = n // 2 - 1
            else:
                b = full_map(a, n, j, p)
                out = r.bath(j, p)
                pos = j
                sweep.append(out["change"])
            z, k = _dense_spectrum(b)
            compare(b, z)
            check("density_change", out["change"] - np.linalg.norm(b - a))
            check("entropy", out["entropy"] - k, LOSS_RADIUS)
            if is_kick:
                check(
                    "root_covariance",
                    np.linalg.norm(z - u @ y @ u.conj().T),
                    ROOT_RADIUS,
                )
            c0 = conditional_information(a, h, n, pos)
            c1 = conditional_information(b, k, n, pos)
            for w in WIDTHS:
                check("cmi_before", c0[w] - out[f"cmi_before{w}"], LOSS_RADIUS)
                check("cmi_after", c1[w] - out[f"cmi_after{w}"], LOSS_RADIUS)
                check(
                    "kick_loss" if is_kick else "bath_loss",
                    c0[w] - c1[w] - out[f"L{w}"],
                    LOSS_RADIUS,
                )
            a, y, h = b, z, k
        changes.append(max(sweep))
    assert min(changes) > 1e-10
    # Include odd support and signed, unnormalised probes in the raw-distance test.
    for index, amp in ((0, -0.85), (1, 1.2j)):
        mpo = [np.eye(4, dtype=complex)[0].reshape(1, 4, 1) for _ in range(n)]
        mpo[-1] = amp * np.eye(4)[2 * index].reshape(1, 4, 1)
        gap = -y.copy()
        gap[index, 0] += amp
        score, radius = r.score(mpo)
        check("score", score - np.linalg.norm(gap), radius)
    return {
        "n": n,
        "v": v,
        "t": t,
        "p": p,
        "bath_maps": 20,
        "kicks": 4,
        "max_abs": maxima,
        "max_bath_change_per_layer": changes,
        "channel_commutator_on_vacuum": channel_check(v, p),
    }


def validate():
    """Full-spin cross-checks of both couplings through four valid kick supports."""
    return {
        "root_radius": ROOT_RADIUS,
        "loss_radius": LOSS_RADIUS,
        "cases": [_validate(v) for v in (0.0, 0.5)],
    }
