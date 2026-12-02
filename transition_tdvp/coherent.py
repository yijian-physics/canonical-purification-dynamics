"""Coherent dissipation benchmarks from arXiv:2610.18983.

The fermions use the open chain of Sec. SIII. The S120 spin chain represents
an interval of the infinite chain, including its two boundary-crossing jumps
as in S125. Dense matrices and entropies are small-system oracles. mpo_rhs
contracts a fixed-bond Lindblad superoperator with an arbitrary density MPO.
"""
from copy import copy
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.linalg import hadamard, toeplitz
from scipy.special import entr, ive


_I = np.eye(2)
_X = np.array([[0., 1.], [1., 0.]])
_Z = np.diag([1., -1.])
_CREATE = np.array([[0., 0.], [1., 0.]])


def entropy(rho):
    eigenvalues = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    if eigenvalues[0] < -1e-10:
        raise ValueError("CMI requires a positive density matrix")
    return float(np.sum(entr(np.maximum(eigenvalues, 0.))))


def _marginal(rho, n, first, length):
    shape = (2**first, 2**length, 2**(n - first - length))
    return np.einsum("abcadc->bd", rho.reshape(shape + shape))


def centered_cmis(rho, n):
    """Single-site A,C separated by b sites in the centered (b+2)-site window."""
    entropies = {}

    def interval(first, length):
        key = (first, length)
        if key not in entropies:
            entropies[key] = entropy(_marginal(rho, n, first, length))
        return entropies[key]

    cmi = {}
    for b in range(1, n - 1):
        first = (n - b - 2) // 2
        cmi[str(b)] = (interval(first, b + 1) + interval(first + 1, b + 1)
                       - interval(first + 1, b) - interval(first, b + 2))
    return cmi


def _spin_at(n, site, operator, string=False):
    before = sparse.csr_matrix([1.])
    for _ in range(site):
        before = sparse.kron(before, _Z if string else _I, format="csr")
    return sparse.kron(sparse.kron(before, operator, format="csr"),
                       sparse.eye(2**(n - site - 1)), format="csr")


def _super(left, right):
    """Local row-major vectorization of rho -> left @ rho @ right."""
    return np.kron(left, right.T)


def _generator_tensor(fermion):
    # Each bond jump has two product terms. Its gain carries the same JW
    # prefix on bra and ket. The prefixes of J†J cancel in both loss terms.
    terms = ((_CREATE, _I), (_Z, _CREATE)) if fermion else ((_X, _I), (_I, _X))
    identity = np.eye(4)
    words = []
    gain_source = 1 if fermion else 0
    for a, b in terms:
        for c, d in terms:
            words.append((gain_source, _super(a, c.T), _super(b, d.T)))
            k, m = c.T @ a, d.T @ b
            words.append((0, -.5 * _super(k, _I), _super(m, _I)))
            words.append((0, -.5 * _super(_I, k), _super(_I, m)))

    # A path starts with identities or Z-conjugations, crosses one word
    # on two adjacent sites, and finishes with identities.
    first_word = 2 if fermion else 1
    final = first_word + len(words)
    w = np.zeros((final + 1, 4, 4, final + 1))
    w[0, :, :, 0] = w[final, :, :, final] = identity
    if fermion:
        w[1, :, :, 1] = _super(_Z, _Z)
    for j, (source, left, right) in enumerate(words, first_word):
        w[source, :, :, j] = left
        w[j, :, :, final] = right
    return w


@dataclass
class CoherentChain:
    n: int
    fermion: bool

    def __post_init__(self):
        if not isinstance(self.n, (int, np.integer)) or self.n < 1:
            raise ValueError("n must be a positive integer")

    @cached_property
    def initial_density(self):
        rho = np.zeros((2**self.n, 2**self.n))
        rho[0, 0] = 1.
        return rho

    @cached_property
    def _jumps(self):
        local = _CREATE if self.fermion else _X
        sites = [_spin_at(self.n, j, local, self.fermion) for j in range(self.n)]
        jumps = [x + y for x, y in zip(sites[:-1], sites[1:])]
        if not self.fermion:
            jumps.extend((sites[0], sites[-1]))
        return [(j, j.conj().T @ j) for j in jumps]

    def rhs(self, rho):
        result = np.zeros_like(rho, dtype=np.result_type(rho, float))
        for j, k in self._jumps:
            result += j @ rho @ j.conj().T - .5 * (k @ rho + rho @ k)
        return result

    @cached_property
    def _bulk(self):
        return _generator_tensor(self.fermion)

    def mpo_rhs(self, rho):
        """Exact up to roundoff, with output bond <= 15 times input bond."""
        if rho.n != self.n:
            raise ValueError("MPO length does not match generator")
        state = copy(rho)
        state.tensors = []
        for j, a in enumerate(rho.tensors):
            w = self._bulk
            if not self.fermion and (j == 0 or j == self.n - 1):
                w = w.copy()
                endpoints = int(j == 0) + int(j == self.n - 1)
                w[0, :, :, -1] += endpoints * (_super(_X, _X) - np.eye(4))
            if j == 0:
                w = w[:2].sum(axis=0, keepdims=True) if self.fermion else w[:1]
            if j == self.n - 1:
                w = w[:, :, :, -1:]
            core = np.einsum("poiq,lir->ploqr", w, a, optimize=True)
            state.tensors.append(core.reshape(w.shape[0]*a.shape[0], 4, w.shape[-1]*a.shape[-1]))
        state.center = self.n - 1
        state.max_bond = max(a.shape[-1] for a in state.tensors)
        return state

    @cached_property
    def _modes(self):
        incidence = np.eye(self.n)[:-1] + np.eye(self.n, k=1)[:-1]
        rates, u = np.linalg.eigh(incidence.T @ incidence)
        rates[0] = 0.  # exactly one dark mode on an open chain, including n=1
        return rates, u

    @cached_property
    def _slater_blocks(self):
        _, u = self._modes
        blocks = []
        for k in range(1, self.n + 1):
            subsets = np.array(list(combinations(range(self.n), k)))
            indices = (2**(self.n - 1 - subsets)).sum(axis=1)
            # The kth exterior power of u changes the occupation basis.
            minors = u[subsets[:, None, :, None], subsets[None, :, None, :]]
            blocks.append((indices, subsets, np.linalg.det(minors)))
        return blocks

    def _fermion_power(self, t, power):
        rates, _ = self._modes
        occupied, empty = -np.expm1(-t*rates), np.exp(-t*rates)
        result = np.zeros_like(self.initial_density)
        result[0, 0] = np.prod(empty)**power
        for indices, modes, transform in self._slater_blocks:
            mask = np.zeros((len(indices), self.n), bool)
            np.put_along_axis(mask, modes, True, axis=1)
            weights = np.prod(np.where(mask, occupied, empty), axis=1)**power
            result[np.ix_(indices, indices)] = (transform * weights) @ transform.T
        return result

    def reference(self, t):
        if not np.isfinite(t) or t < 0:
            raise ValueError("t must be finite and nonnegative")
        if self.fermion:
            return self._fermion_power(t, 1.)
        # S125 is diagonal dephasing in the X basis. Rotate back to match
        # the computational-basis Lindblad generator and the Z-polarized input.
        transform = hadamard(2**self.n) * (2.**(-.5*self.n))
        return transform @ spin_interval_xbasis(self.n, t) @ transform.T

    def observables(self, rho):
        return {"cmi": centered_cmis(rho, self.n)}


class OpenFermionChain(CoherentChain):
    def reference_root(self, t):
        """Root from exact mode populations, retaining tiny nonzero occupations."""
        if not np.isfinite(t) or t < 0:
            raise ValueError("t must be finite and nonnegative")
        return self._fermion_power(t, .5)


def make_fermion(n):
    return OpenFermionChain(n, True)


def make_s120(n):
    return CoherentChain(n, False)


def spin_interval_xbasis(length, t):
    """Exact interval rho in the X basis, including both boundary bonds (S125)."""
    labels = np.arange(2**length)
    spin = 1. - 2. * ((labels[:, None] >> np.arange(length - 1, -1, -1)) & 1)
    # Elementwise squared differences of each commuting jump eigenvalue.
    cost = np.zeros((len(spin), len(spin)))
    for value in (spin[:, 0], spin[:, -1], *(spin[:, j] + spin[:, j + 1] for j in range(length - 1))):
        cost += (value[:, None] - value[None, :])**2
    return np.exp(-.5 * t * cost) / len(spin)


def infinite_fermion_entropy(length, t):
    """Entropy from a principal block of N=1-exp(-tK) on the infinite chain."""
    distance = np.arange(length)
    kernel = -(-1.)**distance * ive(distance, 2*t)
    kernel[0] += 1.
    occupations = np.clip(np.linalg.eigvalsh(toeplitz(kernel)), 0., 1.)
    return float(np.sum(entr(occupations) + entr(1. - occupations)))


def initial_cmi_slope(buffer):
    """Common derivative at 0+ (S5); sum the nonextensive tail stably."""
    # h_L has an L-independent part and a part affine in L that both cancel.
    # The rapidly convergent expansion in zeta(2k+1) avoids entropy cancellation.
    from scipy.special import zeta
    k = np.arange(1, 24, dtype=float)
    def tail(length):
        return -2 * np.sum(zeta(2*k+1) * (2.*(length+1))**(-2*k))
    return 2*tail(buffer+1) - tail(buffer) - tail(buffer+2)
