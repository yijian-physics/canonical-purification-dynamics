"""Reuse transfer prefixes in the local Gram systems for supplied product jumps."""

from functools import lru_cache
import numpy as np
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from ..projected import _COORDS
from ..vacuum_spatial_tdvp.pump_spatial import pair_ops


class WordFit:
    """Compile the Gram entries needed by fixed jump neighborhoods.

    All operators use ordinary qubit matrices. Strings such as a fermionic
    parity prefix are a property of the supplied dictionary. Equivalent
    product prefixes share a single transfer. Identity suffixes close against
    one backward sweep of the current root.
    """

    def __init__(self, words, channels):
        words = np.asarray(words, complex)
        if words.ndim != 4 or words.shape[2:] != (2, 2) or not np.isfinite(words).all():
            raise ValueError("expected finite qubit product words")
        m, self.n = words.shape[:2]
        self.count = m
        self.nodes = []
        self.transfers = []
        self.fits = []
        tokens = {}
        nodes = {}

        def token(op):
            op = op.copy()
            # Canonicalize signed zeros from complex matrix products.
            op.real[op.real == 0] = 0.0
            op.imag[op.imag == 0] = 0.0
            key = op.tobytes()
            if key not in tokens:
                tokens[key] = len(tokens)
                self.transfers.append(
                    [(p, q, op[p, q]) for p, q in zip(*np.nonzero(op))]
                )
            return tokens[key]

        ident = token(np.eye(4, dtype=complex))
        alphabet, ids = np.unique(words.reshape(-1, 4), axis=0, return_inverse=True)
        alphabet = alphabet.reshape(-1, 2, 2)
        ids = ids.reshape(m, self.n)

        # The local superoperators below give <X W_a, X W_b> and <X W_a, W_b X>.
        @lru_cache(maxsize=None)
        def pair_token(which, i, j):
            a, b = alphabet[i], alphabet[j]
            op = (
                np.kron(b, a.conj())
                if which
                else np.kron(np.eye(2), (b @ a.conj().T).T)
            )
            return token(op)

        # Small repeated alphabets, including JW strings, support vectorized lookup.
        # For site-dependent complex words, compile only pairs requested by a channel.
        letters = range(len(alphabet))
        tables = (
            np.array(
                [
                    [[pair_token(k, i, j) for j in letters] for i in letters]
                    for k in range(2)
                ]
            )
            if len(alphabet) <= 32
            else None
        )
        memo = {}

        def entry(which, a, b):
            key = (which, a, b)
            if key in memo:
                return memo[key]
            sequence = (
                tables[which, ids[a], ids[b]]
                if tables is not None
                else np.fromiter(
                    (pair_token(which, i, j) for i, j in zip(ids[a], ids[b])),
                    int,
                    self.n,
                )
            )
            used = np.flatnonzero(sequence != ident)
            end = int(used[-1] + 1) if len(used) else 0
            parent = 0
            for j, tok in enumerate(sequence[:end]):
                edge = (parent, int(tok))
                if edge not in nodes:
                    nodes[edge] = len(self.nodes) + 1
                    self.nodes.append((parent, j, int(tok)))
                parent = nodes[edge]
            memo[key] = parent
            return parent

        for weights, indices in channels:
            weights = np.asarray(weights, complex)
            indices = np.asarray(list(indices))
            if (
                weights.shape != (m,)
                or not np.isfinite(weights).all()
                or indices.ndim != 1
                or not np.issubdtype(indices.dtype, np.integer)
                or len(np.unique(indices)) != len(indices)
                or len(indices) == 0
                or np.any((indices < 0) | (indices >= m))
            ):
                raise ValueError("invalid jump neighborhood")
            support = np.flatnonzero(weights)
            gram = np.array([[entry(0, a, b) for b in indices] for a in indices])
            cross = np.array(
                [[entry(1, a, b) for b in support] for a in indices], dtype=int
            )
            self.fits.append((indices, support, weights[support], gram, cross))
        pair_token.cache_clear()
        self.needed = {n for *_, g, c in self.fits for n in np.r_[g.ravel(), c.ravel()]}
        # Free a prefix after its final outgoing contraction.
        last = {}
        for i, (parent, _, _) in enumerate(self.nodes, 1):
            last[parent] = i
        self.last = last

    def coefficients(self, x):
        if x.n != self.n:
            raise ValueError("root and word lengths differ")
        right = [None] * (x.n + 1)
        right[-1] = np.ones((1, 1))
        for j in reversed(range(x.n)):
            a = x.tensors[j]
            right[j] = sum(
                a[:, p, :] @ right[j + 1] @ a[:, p, :].conj().T for p in range(4)
            )
        values = np.zeros(len(self.nodes) + 1, complex)
        values[0] = right[0].item()
        live = {0: np.ones((1, 1))}
        for i, (parent, j, token) in enumerate(self.nodes, 1):
            a = x.tensors[j]
            env = live[parent]
            z = sum(
                (
                    weight * (a[:, p, :].conj().T @ env @ a[:, q, :])
                    for p, q, weight in self.transfers[token]
                ),
                np.zeros((a.shape[2], a.shape[2]), complex),
            )
            if i in self.needed:
                values[i] = np.einsum("ij,ji->", z, right[j + 1])
            if i in self.last:
                live[i] = z
            if self.last[parent] == i:
                del live[parent]
        coeff = np.zeros((self.count, self.count), complex)
        for indices, support, w, g, c in self.fits:
            z = np.linalg.lstsq(values[g], values[c] @ w, rcond=1e-8)[0]
            coeff[np.ix_(support, indices)] += np.outer(w, z.conj()) / 2
        return (coeff + coeff.conj().T) / 2


@lru_cache(maxsize=8)
def pump_fit(n, gamma, radius):
    words = np.tile(np.eye(2), (n, n, 1, 1))
    for j in range(n):
        words[j, :j] = np.diag([1.0, -1.0])
        words[j, j] = [[0.0, 0.0], [1.0, 0.0]]
    channels = []
    for j in range(n):
        for length, rate in ((1, gamma), (2, 1.0)):
            if j + length <= n and rate:
                weights = np.zeros(n)
                weights[j : j + length] = np.sqrt(rate)
                channels.append(
                    (weights, range(max(0, j - radius), min(n, j + length + radius)))
                )
    return WordFit(words, channels)


def fast_seed(x, space, gamma, radius):
    coeff = pump_fit(x.n, gamma, radius).coefficients(x).real
    rails = [
        np.einsum("ps,lsir->lpir", _COORDS.conj(), a, optimize=True)
        for a in pair_ops(x.n, coeff)
    ]
    return encode_action(space.frame, rails, x).real


class JumpFitSeed:
    """Callable initial force for MPOModel using product-word jump operators.

    A channel contains the jump's amplitudes in the word dictionary (including
    square roots of rates) and the indices allowed in its fitted modular image.
    The generic encoder handles arbitrary complex words. Models may evaluate
    the same rotation with a smaller MPO when they have an exact encoding.
    """

    def __init__(self, words, channels):
        self.words = np.array(words, dtype=complex, copy=True)
        self.fit = WordFit(self.words, channels)

    def __call__(self, space, x, prior, b):
        from .pump_signed import encode_word_rotation

        return encode_word_rotation(x, space, self.words, self.fit.coefficients(x))
