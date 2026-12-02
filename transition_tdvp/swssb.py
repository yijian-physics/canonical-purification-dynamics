"""Zhang's 1+1d periodic SWSSB process, arXiv:2605.29113, Eqs. (1)–(3).

Site 0 is the most significant bit. The computational labels 0 and 1 denote
the + and - eigenstates of physical X. Each site has an independent unit-rate
Poisson clock. All population generators act on column vectors.
"""
from copy import copy
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply, spsolve
from scipy.special import entr


def _check(n, alpha):
    if not isinstance(n, (int, np.integer)) or n < 3:
        raise ValueError("The periodic triple update needs at least three sites.")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1].")


def _local_populations():
    absorb = np.zeros((4, 4))
    # The occupation of the left site becomes left XOR right; right is cleared.
    absorb[[0, 2, 2, 0], np.arange(4)] = 1
    scramble = np.zeros((8, 8))
    for sector in ([0], [1, 2, 4, 7], [3, 5, 6]):
        scramble[np.ix_(sector, sector)] = 1 / len(sector)
    return absorb, scramble


ABSORB, SCRAMBLE = _local_populations()


def _transitions(n, alpha, states):
    """Yield arrays of source-column positions, destination words and rates."""
    for j in range(n):
        bits = [1 << (n - 1 - k % n) for k in (j - 1, j, j + 1)]
        if alpha < 1:
            src = np.flatnonzero(states & bits[1])
            yield src, states[src] ^ (bits[0] | bits[1]), 1 - alpha
        if alpha > 0:
            triple = sum(((states & mask) != 0).astype(int) << (2 - i)
                         for i, mask in enumerate(bits))
            for start in range(1, 8):
                src = np.flatnonzero(triple == start)
                for end in np.flatnonzero(SCRAMBLE[:, start]):
                    if start == end:
                        continue
                    mask = sum(bits[i] for i in range(3) if (start ^ end) & (4 >> i))
                    yield src, states[src] ^ mask, alpha * SCRAMBLE[end, start]


def _generator(n, alpha, states, destination_index):
    rows, cols, rates = [], [], []
    for src, dst, rate in _transitions(n, alpha, states):
        rows.append(destination_index[dst])
        cols.append(src)
        rates.append(np.full(src.size, rate))
    size = states.size
    moves = sparse.coo_matrix((np.concatenate(rates), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(size, size)).tocsr()
    return (moves - sparse.diags(np.asarray(moves.sum(axis=0)).ravel())).tocsr()


def swssb_generator(n, alpha):
    """Full 2**n population generator for finite-system verification."""
    _check(n, alpha)
    states = np.arange(2**n)
    return _generator(n, alpha, states, states)


@lru_cache(maxsize=8)
def _ring_orbits(n):
    states = np.arange(2**n)
    weights = np.fromiter((bin(i).count("1") for i in states), int, states.size)
    odd = states[weights % 2 == 1]
    rotated = odd.copy()
    representatives = odd.copy()
    for _ in range(1, n):
        rotated = ((rotated << 1) & (2**n - 1)) | (rotated >> (n - 1))
        representatives = np.minimum(representatives, rotated)
    reps, index, counts = np.unique(representatives, return_inverse=True, return_counts=True)
    destination_index = np.full(states.size, -1)
    destination_index[odd] = index
    return odd, reps, destination_index, counts


def stationary_populations(n, alpha):
    """Solve the odd stationary state exactly up to sparse linear solve accuracy.

    Translation symmetry lumps the chain into orbits. Entries of the reduced
    solution are orbit masses. A state with a shorter orbit gets the correct
    multiplicity on expansion.
    """
    _check(n, alpha)
    odd, reps, index, counts = _ring_orbits(n)
    p = np.zeros(2**n)
    if alpha == 0:
        p[1 << np.arange(n)] = 1 / n
    elif alpha == 1:
        p[odd] = 1 / odd.size
    else:
        q = _generator(n, alpha, reps, index)
        tail = spsolve(q[1:, 1:].tocsc(), -q[1:, 0].toarray().ravel())
        masses = np.r_[1., tail]
        masses /= masses.sum()
        if np.min(masses) < -1e-14 or np.linalg.norm(q @ masses, 1) > 1e-11:
            raise ArithmeticError("stationary solution failed positivity or residual check")
        masses = np.maximum(masses, 0)
        masses /= masses.sum()
        p[odd] = (masses / counts)[index[odd]]
    return p


def _marginal(arr, sites, n):
    rest = [k for k in range(n) if k not in sites]
    order = list(sites) + rest
    dim = 2**len(sites)
    if arr.ndim == 1:
        return arr.reshape((2,) * n).transpose(order).reshape(dim, -1).sum(axis=1)
    doubled = order + [k + n for k in order]
    tensor = arr.reshape((2,) * (2*n)).transpose(doubled).reshape(dim, -1, dim, 2**len(rest))
    return np.trace(tensor, axis1=1, axis2=3)


def _entropy(arr):
    vals = arr if arr.ndim == 1 else np.linalg.eigvalsh(arr)
    if vals.min() < -1e-11:
        raise ValueError("physical observable requires a positive state")
    return float(entr(np.maximum(vals, 0.)).sum())


def swssb_observables(state, n):
    """Ring CMI in nats, defect density, and antipodal two-flip Holevo fidelity.

    A is site 0, B has w sites on each side of A, C is the entire complement.
    This geometry retains the odd-sector parity condition of Fig. 1.
    """
    state = np.asarray(state)
    if state.ndim == 2 and np.count_nonzero(state) == np.count_nonzero(np.diag(state)):
        state = np.diag(state).real
    p = state if state.ndim == 1 else np.diag(state).real
    words = np.arange(2**n)
    weights = np.fromiter((bin(i).count("1") for i in words), int, words.size)
    flip = (1 << (n - 1)) | (1 << (n - 1 - n//2))
    if state.ndim == 1:
        root = np.sqrt(np.maximum(p, 0))
        fidelity = root @ root[words ^ flip]
    else:
        vals, vectors = np.linalg.eigh(state)
        root = (vectors * np.sqrt(np.maximum(vals, 0))) @ vectors.conj().T
        fidelity = np.vdot(root, root[np.ix_(words ^ flip, words ^ flip)]).real
    s_full = _entropy(state)
    s_bc = _entropy(_marginal(state, list(range(1, n)), n))
    cmi = {}
    for width in range((n - 2)//2 + 1):
        b = list(range(1, width + 1)) + list(range(n - width, n))
        cmi[str(width)] = _entropy(_marginal(state, [0] + b, n)) + s_bc - s_full - _entropy(_marginal(state, b, n))
    return dict(cmi=cmi, defect_density=float(p @ weights / n), fidelity=float(fidelity),
                even_weight=float(p[weights % 2 == 0].sum()))


def _apply_local_update(rho, n, sites, kernel):
    """CPTP measure and prepare on the selected sites, preserving the exterior."""
    rest = [k for k in range(n) if k not in sites]
    perm = list(sites) + rest
    order = perm + [n+k for k in perm]
    size, outside = 2**len(sites), 2**len(rest)
    blocks = rho.reshape((2,) * (2*n)).transpose(order).reshape(size, outside, size, outside)
    out = np.zeros(blocks.shape, dtype=np.result_type(blocks.dtype, kernel.dtype))
    i = np.arange(size)
    out[i, :, i, :] = np.einsum('os,sij->oij', kernel, blocks[i, :, i, :])
    return out.reshape((2,) * (2*n)).transpose(np.argsort(order)).reshape(rho.shape)


def _channel_train(n, sites, kernel):
    """Factor a two-/three-site stochastic update in site order, including wraps.

    Local labels are identity and the four maps |s><s| -> |o><o|. The latter
    annihilate input coherences at the measured sites. Across gaps the virtual
    channel index propagates unchanged while the local physical map is identity.
    """
    k = len(sites)
    positions = np.argsort(sites)
    axes = [axis for j in positions for axis in (j, k + j)]
    block = kernel.reshape((2,) * (2*k)).transpose(axes)
    local = {}
    rank = 1
    for site in sorted(sites)[:-1]:
        u, sig, v = np.linalg.svd(block.reshape(rank*4, -1), full_matrices=False)
        r = np.count_nonzero(sig > 1e-14 * sig[0])
        local[site] = u[:, :r].reshape(rank, 4, r)
        block = sig[:r, None] * v[:r]
        rank = r
    local[max(sites)] = block.reshape(rank, 4, 1)
    result, rank = [], 1
    for j in range(n):
        if j in local:
            a = local[j]
            core = np.zeros((a.shape[0], 5, a.shape[-1]))
            core[:, 1:, :] = a
        else:
            core = np.zeros((rank, 5, rank))
            core[:, 0, :] = np.eye(rank)
        rank = core.shape[-1]
        result.append(core)
    return result


def _superoperator(n, alpha):
    """Build the summed channel MPO once, using only polynomial-size tensors."""
    from scipy.linalg import block_diag

    identity = np.array([1., 0., 0., 0., 0.]).reshape(1, 5, 1)
    terms = [[identity.copy() for _ in range(n)]]
    terms[0][0] *= -n
    for j in range(n):
        left, right = (j-1) % n, (j+1) % n
        for sites, kernel, rate in (([left, j], ABSORB, 1-alpha),
                                    ([left, j, right], SCRAMBLE, alpha)):
            if rate:
                term = _channel_train(n, sites, kernel)
                term[0] *= rate
                terms.append(term)
    # Sum by direct sum of virtual indices, then remove linearly dependent
    # directions at roundoff. No object grows with the physical Hilbert size.
    total = [np.concatenate([t[0] for t in terms], axis=2)]
    for j in range(1, n-1):
        total.append(np.stack([block_diag(*[t[j][:, s, :] for t in terms])
                               for s in range(5)], axis=1))
    total.append(np.concatenate([t[-1] for t in terms], axis=0))
    for j in range(n-1, 0, -1):
        a = total[j]
        q, r = np.linalg.qr(a.reshape(a.shape[0], -1).T)
        total[j] = q.T.reshape(-1, 5, a.shape[-1])
        total[j-1] = total[j-1] @ r.T
    for j in range(n-1):
        a = total[j]
        u, sig, v = np.linalg.svd(a.reshape(-1, a.shape[-1]), full_matrices=False)
        r = np.count_nonzero(sig > 1e-14 * sig[0])
        total[j] = u[:, :r].reshape(a.shape[0], 5, r)
        total[j+1] = np.tensordot(sig[:r, None] * v[:r], total[j+1], axes=(1, 0))
    maps = np.zeros((5, 4, 4))
    maps[0] = np.eye(4)
    for o in range(2):
        for s in range(2):
            maps[1 + 2*o + s, 3*o, 3*s] = 1.
    return [np.einsum("asb,soi->aoib", core, maps) for core in total]


@dataclass
class SWSSBModel:
    n: int
    alpha: float
    kick: float = .1

    def __post_init__(self):
        _check(self.n, self.alpha)
        if not 0 <= self.kick <= 1:
            raise ValueError("kick must lie in [0, 1]")

    @cached_property
    def generator(self):
        return swssb_generator(self.n, self.alpha)

    @cached_property
    def stationary(self):
        return stationary_populations(self.n, self.alpha)

    @cached_property
    def initial(self):
        words = np.arange(2**self.n)
        occupied = (words & (1 << (self.n-1))) != 0
        dest = words ^ np.where(occupied, (1 << (self.n-1)) | 1, 0)
        after = np.bincount(dest, weights=self.stationary, minlength=words.size)
        return (1-self.kick)*self.stationary + self.kick*after

    @property
    def initial_density(self):
        return np.diag(self.initial)

    @property
    def stationary_density(self):
        return np.diag(self.stationary)

    def rhs(self, rho):
        # The paper specifies classical dynamics after fast X decoherence.
        # The selected CPTP extension agrees exactly on that invariant algebra.
        if np.count_nonzero(rho) == np.count_nonzero(np.diag(rho)):
            return np.diag(self.generator @ np.diag(rho))
        out = -self.n * np.asarray(rho, dtype=np.result_type(rho, float))
        for j in range(self.n):
            left = (j - 1) % self.n
            right = (j + 1) % self.n
            out += (1-self.alpha) * _apply_local_update(rho, self.n, [left, j], ABSORB)
            out += self.alpha * _apply_local_update(rho, self.n, [left, j, right], SCRAMBLE)
        return out

    @cached_property
    def _liouville_train(self):
        return _superoperator(self.n, self.alpha)

    def mpo_rhs(self, rho):
        """Act with the full periodic generator on a density MPO."""
        if rho.n != self.n:
            raise ValueError("MPO length does not match generator")
        out = copy(rho)
        out.tensors = []
        for w, a in zip(self._liouville_train, rho.tensors):
            core = np.einsum("poiq,lir->ploqr", w, a, optimize=True)
            out.tensors.append(core.reshape(w.shape[0]*a.shape[0], 4, w.shape[-1]*a.shape[-1]))
        out.center = self.n - 1
        out.max_bond = max(a.shape[-1] for a in out.tensors)
        return out

    def reference(self, t):
        if t < 0:
            raise ValueError("physical time must be nonnegative")
        return np.diag(expm_multiply(t * self.generator, self.initial))

    def observables(self, rho):
        obs = swssb_observables(rho, self.n)
        obs['stationary_population_l1'] = float(np.linalg.norm(np.diag(rho).real - self.stationary, 1))
        return obs


def make_swssb(n, alpha, kick=0.1):
    """Relax a controlled local perturbation of the target odd steady state.

    With probability kick the absorbing update acts once at pair (n-1, 0).
    A mixture preserves full support in the odd sector at interior alpha.
    """
    return SWSSBModel(n, alpha, kick)
