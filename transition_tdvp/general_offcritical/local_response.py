"""Generic force seed from local generator terms and reduced densities of X²."""

import numpy as np
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from ..projected import _COORDS, _LEFT, _transform


def interleave(matrix, width):
    pairs = matrix.reshape((2,) * (2 * width))
    order = [i for j in range(width) for i in (j, j + width)]
    return pairs.transpose(order).reshape((4,) * width)


def word_cores(matrix, width):
    tensor = interleave(matrix, width)
    left = 1
    result = []
    for _ in range(width - 1):
        u, s, v = np.linalg.svd(tensor.reshape(left * 4, -1), full_matrices=False)
        rank = max(1, int(np.sum(s > 8 * np.finfo(float).eps * s[0])))
        result.append(u[:, :rank].reshape(left, 4, rank))
        tensor = s[:rank, None] * v[:rank]
        left = rank
    return result + [tensor.reshape(left, 4, 1)]


def operator_sum(n, terms):
    """Sum contiguous operator trains with a separate rail only on crossed cuts."""
    dimensions = [2] * (n + 1)
    entries = [[] for _ in range(n)]
    for start, cores in terms:
        left = slice(0, 1)
        for offset, a in enumerate(cores):
            j = start + offset
            if offset + 1 == len(cores):
                right = slice(1, 2)
            else:
                right = slice(dimensions[j + 1], dimensions[j + 1] + a.shape[-1])
                dimensions[j + 1] = right.stop
            entries[j].append((left, right, a))
            left = right
    ident = np.eye(2).ravel()
    result = []
    for j, pieces in enumerate(entries):
        a = np.zeros((dimensions[j], 4, dimensions[j + 1]), complex)
        a[0, :, 0] = a[1, :, 1] = ident
        for l, r, v in pieces:
            a[l, :, r] += v
        if j == 0:
            a = a[:1]
        if j == n - 1:
            a = a[:, :, 1:2]
        result.append(a)
    return result


def environments(x):
    left = [np.ones((1, 1))]
    for a in x.tensors:
        left.append(sum(a[:, p, :].conj().T @ left[-1] @ a[:, p, :] for p in range(4)))
    right = [None] * (x.n + 1)
    right[-1] = np.ones((1, 1))
    for j in reversed(range(x.n)):
        a = x.tensors[j]
        right[j] = sum(
            a[:, p, :] @ right[j + 1] @ a[:, p, :].conj().T for p in range(4)
        )
    return left, right


def marginal(x, left, right, start, width):
    a = x.tensors[start]
    for j in range(start + 1, start + width):
        a = np.tensordot(a, x.tensors[j], axes=(-1, 0))
    paired = a.reshape((a.shape[0],) + (2, 2) * width + (a.shape[-1],))
    perm = [0, *range(1, 2 * width + 1, 2), *range(2, 2 * width + 1, 2), 2 * width + 1]
    block = paired.transpose(perm).reshape(a.shape[0], 2**width, 2**width, a.shape[-1])
    return np.einsum(
        "ab,bujr,rs,avjs->uv",
        left[start],
        block,
        right[start + width],
        block.conj(),
        optimize=True,
    )


class LocalResponse:
    """Build an initial tangent from a list of (start, width, local_generator).

    Each generator acts on the complete window density. Windows may include
    extra spectator sites. MINRES subsequently solves the global projection.
    """

    def __init__(self, terms, cutoff=1e-12):
        self.terms = tuple(terms)
        if not np.isfinite(cutoff) or not 0 <= cutoff < 1:
            raise ValueError("local relative cutoff must lie in [0,1)")
        self.cutoff = cutoff

    def __call__(self, space, x, prior, b):
        left, right = environments(x)
        words = []
        for start, width, apply in self.terms:
            if start < 0 or width < 1 or start + width > x.n:
                raise ValueError("local generator window falls outside the chain")
            rho = marginal(x, left, right, start, width)
            p, u = np.linalg.eigh((rho + rho.conj().T) / 2)
            s = np.sqrt(np.maximum(p, 0))
            sums = (s[:, None] + s) ** 2
            rhs = u.conj().T @ apply(rho) @ u
            local = np.divide(
                2 * rhs, sums, out=np.zeros_like(rhs), where=sums > self.cutoff * p[-1]
            )
            coeff = u @ local @ u.conj().T
            words.append((start, word_cores((coeff + coeff.conj().T) / 2, width)))
        cores = operator_sum(x.n, words)
        ops = [np.einsum("asb,ist->aitb", a, _LEFT) for a in cores]
        return encode_action(space.frame, ops, _transform(x, _COORDS.conj())).real
