"""Offline bath diagnostics. All case and reference information stays outside timed code."""

import sys
from functools import lru_cache

import numpy as np
from scipy import sparse

from ..adaptive_bond_scaling.design import DATA, T, design, hash_obj, read, ref, save
from ..multilayer_scaling.driven import LOSS_RADIUS, WIDTHS, _initial
from ..noncommuting_drive.protocol import decode


def z(y):
    """Unnormalized <Z_i> from YY†. Physical arrays or MPOs, row-major local symbols."""
    if isinstance(y, np.ndarray):
        if y.ndim != 2 or y.shape[0] != y.shape[1] or y.shape[0] & (y.shape[0] - 1):
            raise ValueError("expected a square spin operator")
        diagonal = np.einsum("ij,ij->i", y, y.conj()).real
        return _spins(y.shape[0].bit_length() - 1, np.arange(len(y)), diagonal).tolist()
    right = [np.ones((1, 1))]
    for core in reversed(y):
        if core.shape[1] != 4:
            raise ValueError("expected TT cores with a four-dimensional physical leg")
        right.append(sum(t @ right[-1] @ t.conj().T for t in core.transpose(1, 0, 2)))
    left = np.ones((1, 1))
    out = []
    for i, core in enumerate(y):
        terms = [t.conj().T @ left @ t for t in core.transpose(1, 0, 2)]
        signed = terms[0] + terms[1] - terms[2] - terms[3]
        out.append(float(np.einsum("ij,ji", signed, right[-i - 2]).real))
        left = sum(terms)
    return out


def _path(case):
    return DATA / "observe" / f"{case}.json.gz"


@lru_cache(4)
def _history(case):
    return read(_path(case))


def metrics(case, i, y):
    """Euclidean errors across all sites, without centering or fitting."""
    row = _history(case)["rows"][i]
    x = np.asarray(z(y))
    return {
        "z": x.tolist(),
        "z_error": float(np.linalg.norm(x - row["z"])),
        "z_omitted_error": float(np.linalg.norm(x - row["z_omitted"])),
        "z_signal": row["z_signal"],
    }


def loss(case, i, left, width):
    """Pre-minus-post CMI and estimated numerical radius, i is 1-based."""
    record = _history(case)
    row = record["rows"][i]
    key = f"{left},{width}"
    if key not in row["loss"]:
        raise KeyError(f"Unmeasured window at {case} event {i}, {key}")
    return row["loss"][key], record["radius"]


def held_loss(targets, i, left, width):
    """Loss for a transfer bath, from the full principal roots before and after it."""
    from ..cmi_loss_lift.s120 import reduced
    from ..dynamical_markov.reference import entropy

    n = len(targets[0]).bit_length() - 1
    if i <= 0 or not (0 <= left <= n - width and width >= 3):
        raise ValueError("invalid transfer bath window")

    def difference(y):
        rho = y @ y.conj().T
        return entropy(rho) - entropy(reduced(rho, n, range(left, left + width)))

    return difference(targets[i]) - difference(targets[i - 1]), LOSS_RADIUS


def _spins(n, words, diagonal):
    return diagonal @ (1 - 2 * ((words[:, None] >> np.arange(n)[::-1]) & 1))


def _row(full, omitted, losses):
    return {
        "z": full,
        "z_omitted": omitted,
        "z_signal": float(np.linalg.norm(full - omitted)),
        "loss": losses,
    }


@lru_cache(None)
def _index(n, left, width):
    """Trace exterior by summing only pairs of words with equal exterior bits."""
    q = np.arange(1 << (n - 1))
    words = np.sort(q ^ (q << 1))
    shift = n - left - width
    inside = (words >> shift) % (1 << width)
    outside = (words >> (shift + width) << shift) | (words % (1 << shift))
    # A fixed exterior determines the parity of the retained word.
    parity = np.bitwise_xor.reduce((inside[:, None] >> np.arange(width)) & 1, axis=1)
    index = np.lexsort((inside, outside, parity))
    return index.reshape(2, -1, 1 << (width - 1))


def _entropy(blocks):
    vals = np.linalg.eigvalsh(blocks)
    pos = vals[vals > 0]
    return -float(pos @ np.log(pos))


def _gain(a, b, n, left, width):
    idx = _index(n, left, width)
    ii, jj = idx[:, :, :, None], idx[:, :, None, :]
    return _entropy(b[ii, jj].sum(axis=1)) - _entropy(a[ii, jj].sum(axis=1))


def _clamped(n, j, w):
    return min(max(0, j - (w - 3) // 2), n - w)


def _standard(n, r):
    return {f"{_clamped(n, r['partition_j'], w)},{w}": r[f"L{w}"] for w in WIDTHS}


def _small(info, events):
    n, p = info["n"], info["p"]
    even, a = _initial(n, info["v"], T)
    sigma = a.copy()

    def spin(x):
        return _spins(n, even, x.diagonal().real)

    rows = [_row(spin(a), spin(sigma), {})]
    worst = 0.0
    for e, r in zip(events, info["rows"]):
        j = e["j"]
        if e["op"] == "kick":
            U = sparse.kron(
                sparse.kron(sparse.eye(2**j), decode(e["U"])),
                sparse.eye(2 ** (n - j - 3)),
                format="csr",
            )[even][:, even]
            b = U @ a @ U.getH()
            sigma = U @ sigma @ U.getH()
            losses = _standard(n, r)
        else:
            perm = np.searchsorted(even, even ^ (5 << (n - j - 3)))
            b = (1 - p) * a + p * a[np.ix_(perm, perm)] if p else a
            losses = {f"0,{n}": 0.0}
            for w in range(3, n):
                for l in range(max(0, j + 3 - w), min(j, n - w) + 1):
                    val = r["entropy_gain"] - _gain(a, b, n, l, w) if p else 0.0
                    assert val >= -LOSS_RADIUS
                    losses[f"{l},{w}"] = val
            for key, val in _standard(n, r).items():
                worst = max(worst, abs(losses[key] - val))
            assert worst < LOSS_RADIUS
        a = b
        rows.append(_row(spin(a), spin(sigma), losses))
    return rows, worst


def observe(case):
    info = read(ref(case))
    n, _v, _p, events = design(case, info["D"])
    assert hash_obj(events) == info["schedule"] and len(events) == len(info["rows"])
    if n <= 11:
        rows, worst = _small(info, events)
    else:
        from .observe_large import large

        rows, worst = large(case, info, events)
    radius = max([LOSS_RADIUS] + [r["e4"] for r in info["rows"]])
    save(
        _path(case),
        {"schedule": info["schedule"], "radius": radius, "standard_gap": worst, "rows": rows},
    )
    print(case, len(rows) - 1, "standard gap", worst, "Z signal", rows[-1]["z_signal"], flush=True)


if __name__ == "__main__":
    for case in sys.argv[1:]:
        observe(case)
