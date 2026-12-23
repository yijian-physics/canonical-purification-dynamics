"""Physical magnetizations for larger cases, only in offline validation."""

from functools import lru_cache

import numpy as np
from scipy import sparse

from ..adaptive_bond_scaling.design import T
from ..adaptive_bond_scaling.large import Observer, _dense, _merge, _nobath
from ..multilayer_scaling.driven import _initial
from ..noncommuting_drive.protocol import decode
from .observe import _row, _spins, _standard


@lru_cache(128)
def _cluster(key):
    """Physical Z of each spin in an isolated independent block, including both ends."""
    a = _dense(key)
    sigma = _dense(_nobath(key))
    bits = np.arange(len(a))
    words = bits ^ (bits << 1)
    n = len(a).bit_length()
    return (
        _spins(n, words, a.diagonal().real),
        _spins(n, words, np.einsum("ij,ij->i", sigma, sigma.conj()).real),
    )


def _cluster_row(r, losses):
    full = np.ones(r.n)
    omitted = full.copy()
    for offset, b, key in r.blocks:
        # At a shared boundary the physical bit is the XOR of the two edge bits.
        sl = slice(2 * offset, 2 * (offset + b) + 1)
        f, o = _cluster(key)
        full[sl] *= f
        omitted[sl] *= o
    return _row(full, omitted, losses)


def _clusters(info, events):
    r = Observer(info["n"])
    rows = [_cluster_row(r, {})]
    for e, row in zip(events, info["rows"]):
        h = e["j"] // 2
        if e["op"] == "bath":
            i = r._position(h)
            off, b, key = r.blocks[i]
            r.blocks[i] = (off, b, ("bath", key, h - off, e["q"]))
        else:
            i = r._position(max(0, h - 1))
            hi = r._position(min(r.n // 2 - 1, h + 1)) + 1
            sub = r.blocks[i:hi]
            off = sub[0][0]
            key = _merge([k for _, _, k in sub])
            r.blocks[i:hi] = [(off, sum(x[1] for x in sub), ("kick", key, h - off, None))]
        rows.append(_cluster_row(r, _standard(r.n, row)))
    return rows


def _interacting(info, events):
    """13 spins. Replay the direct physical density and the no-bath control in strips."""
    n = info["n"]
    even, a = _initial(n, info["v"], T)
    _initial.cache_clear()
    a = a.copy()
    sigma = a.copy()

    def spin(x):
        return _spins(n, even, x.diagonal().real)

    rows = [_row(spin(a), spin(sigma), {})]
    for e, row in zip(events, info["rows"]):
        j = e["j"]
        if e["op"] == "kick":
            u = sparse.kron(
                sparse.kron(sparse.eye(2**j), decode(e["U"])),
                sparse.eye(2 ** (n - j - 3)),
                format="csr",
            )[even][:, even]
            for x in (a, sigma):
                for b, g in ((x, u), (x.T, u.conj())):
                    for k in range(0, len(x), 128):
                        b[:, k : k + 128] = g @ b[:, k : k + 128]
        else:
            p = e["q"]
            perm = np.searchsorted(even, even ^ (5 << (n - j - 3)))
            index = np.arange(len(even))
            first = index[index < perm]
            for k in range(0, len(first), 64):
                ids = first[k : k + 64]
                pair = perm[ids]
                # Both rows use the old values.
                diff = p * (a[np.ix_(pair, perm)] - a[ids])
                a[ids] += diff
                a[pair] -= diff[:, perm]
        rows.append(_row(spin(a), spin(sigma), _standard(n, row)))
    return rows


def large(case, info, events):
    if info["observer"] == "clusters":
        return _clusters(info, events), None
    assert info["observer"] == "bell" and info["n"] == 13
    return _interacting(info, events), None
