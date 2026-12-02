"""Polynomial short-channel observer on low-particle or low-hole subspaces.

Only a local channel from the supplied numerical endpoint is evaluated. The
square root of the compressed output is a comparison object, never a TDVP state.
"""

from functools import lru_cache
from itertools import combinations
from math import comb, sqrt
import numpy as np
from scipy import sparse

from ..coherent_long_time.spin import physical_basis
from ..coherent_long_time import tdvp
from ..vacuum_spatial_tdvp.observers import _principal, _omitted_weight
from factor_tdvp.tangent_solver import tn


def sectors(n, degree, limit, holes=False):
    """Enforce a fixed-size shell budget before allocating even its word list."""
    if n < 2 or degree < 0 or limit < 1:
        raise ValueError("invalid sector or size budget")
    k = 0
    size = 1
    while k + 1 <= min(degree, n - 1) and size + comb(n, k + 1) <= limit:
        k += 1
        size += comb(n, k)
    words = np.full((size, n), int(holes), np.int8)
    index = 0
    for j in range(k + 1):
        for sites in combinations(range(n), j):
            words[index, list(sites)] = int(not holes)
            index += 1
    return words, k


def norm_partition(cores, k, holes):
    """Squared Frobenius weights inside/outside PXP using stacked QR.

    A separate positive sum tracks each truncated row and column count. Even a
    tiny outside norm is measured directly without subtracting O(1) numbers.
    """
    factors = {(0, 0): np.ones((1, 1))}
    for a in cores:
        groups = {}
        for (i, j), factor in factors.items():
            for s in range(4):
                key = (
                    min(i + ((s // 2) ^ holes), k + 1),
                    min(j + ((s % 2) ^ holes), k + 1),
                )
                groups.setdefault(key, []).append(factor @ a[:, s, :])
        factors = {
            key: np.linalg.qr(np.vstack(group), mode="r")
            for key, group in groups.items()
        }
    weights = {key: float(np.vdot(v, v).real) for key, v in factors.items()}
    return (
        sum(weights.values()),
        sum(w for (i, j), w in weights.items() if i > k or j > k),
        sum(w for (i, j), w in weights.items() if i > k),
    )


def density(x, bond_limit):
    # Form XX†, which is PSD for every input including a complex numerical root.
    if x.bond_dimension() ** 2 > bond_limit:
        raise ValueError("certificate square-bond budget exhausted")
    out = tn.MPS(x.n, max_bond=x.bond_dimension() ** 2)
    out.tensors = []
    for a in x.tensors:
        l, _, r = a.shape
        v = a.reshape(l, 2, 2, r)
        out.tensors.append(
            np.einsum("aikb,cjkd->acijbd", v, v.conj(), optimize=True).reshape(
                l * l, 4, r * r
            )
        )
    return out


@lru_cache(maxsize=12)
def pump_jumps(n, k, holes):
    size = sum(comb(n, j) for j in range(k + 1))
    words, _ = sectors(n, k, size, holes)
    ids = {w.tobytes(): i for i, w in enumerate(words)}
    annihilators = []
    for j in range(n):
        rows, cols, vals = [], [], []
        for col, w in enumerate(words):
            if w[j]:
                v = w.copy()
                v[j] = 0
                row = ids.get(v.tobytes())
                if row is not None:
                    rows.append(row)
                    cols.append(col)
                    vals.append(1 - 2 * (int(w[:j].sum()) % 2))
        annihilators.append(sparse.csr_matrix((vals, (rows, cols)), shape=(size, size)))
    gains = []
    loss = sparse.csr_matrix((size, size))
    for a, b in zip(annihilators, annihilators[1:]):
        c = a + b
        j = c.T.tocsr()
        gains.append(j)
        # Particle truncation loses gains from its top shell; keep their exact loss.
        loss = loss + (c @ j if holes else 2 * sparse.eye(size) - j @ c)
    return gains, loss.tocsr()


def pump_channel(block, n, k, holes, h, order):
    """Taylor on a trace-nonincreasing CP block, with an analytic trace tail."""
    gains, loss = pump_jumps(n, k, holes)
    term = block
    result = block.copy()
    # ||L||_{1->1} <= 4(N-1); Taylor's integral tail uses trace contraction.
    tail = float(np.trace(block).real)
    for j in range(1, order + 1):
        value = -0.5 * (loss @ term + (loss @ term.T).T)
        for gain in gains:
            value += (gain @ (gain @ term).T).T
        term = value * (h / j)
        result += term
        tail *= 4 * (n - 1) * h / j
    return result, max(0.0, tail) * 4 * (n - 1) * h / (order + 1)


def local(
    model, x, y, h, *, degree=3, size_limit=64, square_limit=256, order=12, holes=False
):
    """Enclose signed distance to the channel on x x† by two finite contractions."""
    if (
        model not in ("pump", "spin")
        or not np.isfinite(h)
        or h <= 0
        or x.n != y.n
        or order < 1
    ):
        raise ValueError("invalid local channel request")
    n = x.n
    words, k = sectors(n, degree, size_limit, holes)
    xx = density(x, square_limit)
    if model == "spin":
        if holes:
            raise ValueError("S120 uses the polarized sector")
        rho = physical_basis(tdvp.channel(xx, h).tensors)
        block = _principal(rho, words)
        omitted = _omitted_weight(rho, k)
        eta = 0.0
        ycores = physical_basis(y.tensors)
    else:
        start = _principal(xx.tensors, words)
        block, eta = pump_channel(start, n, k, holes, h, order)
        _, _, outside = norm_partition(x.tensors, k, holes)
        # The low-hole image is invariant. Particle gain cannot return to
        # the low-particle block, so its lost trace bounds the outgoing mass.
        omitted = (
            outside if holes else outside + max(0.0, np.trace(start - block).real + eta)
        )
        ycores = y.tensors
    mass, U = np.linalg.eigh((block + block.conj().T) / 2)
    negative = float(-np.minimum(mass, 0).sum())
    root = (U * np.sqrt(np.maximum(0.0, mass))) @ U.conj().T
    yy = _principal(ycores, words)
    _, outside, _ = norm_partition(ycores, k, holes)
    signed = float(np.hypot(np.linalg.norm(yy - root), sqrt(outside)))
    radius = sqrt(2 * omitted) + sqrt(eta + negative)
    # Norm projection onto this subspace is also contractive.
    return dict(
        lower=max(0.0, signed - radius),
        upper=float(signed + radius),
        space=len(words),
        degree=k,
        holes=holes,
        projected_distance=signed,
        omitted_mass=float(omitted),
        channel_trace_tail=eta,
        negative_trace=negative,
    )
