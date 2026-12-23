"""Independent exact sector observer for the driven 13-spin interacting paths."""

import os
import resource
import sys
import time

import numpy as np
from scipy.linalg import eigh

from ..multilayer_scaling.driven import LOSS_RADIUS, ROOT_RADIUS, WIDTHS
from ..noncommuting_drive.protocol import THREADS
from ..rank_controlled_siip.reference import basis
from .design import T, design, envelope, hash_obj, ref, roots, save


def initial(m, v):
    # Embed in Bell coordinates. Label 3 is exchange odd.
    a = basis.density(m, T, v)
    d = 4**m
    r = np.zeros((d, d), complex)
    for ix, k, order in basis._blocks(m):
        z = a[ix].reshape((3,) * (2 * k)).transpose(order).reshape(3**k, 3**k)
        labels = np.zeros(1, int)
        for item in ix:
            ids = [3] if item == 9 else np.arange(3)
            labels = (labels[:, None] * 4 + ids).ravel()
        r[np.ix_(labels, labels)] = z
    assert abs(r.trace() - 1) < 1e-11
    return r


def pulse(a, m, i, v):
    # F=XX diagonal in Bell coordinates. Left Z exchanges +/-; right Z
    # has an additional sign on odd pair parity. All labels are big endian.
    bits = np.arange(len(a))

    def bit(k):
        return 1 << (2 * (m - 1 - k))

    prev = bit(i - 1) if i else 0
    here = bit(i)
    nxt = bit(i + 1) if i + 1 < m else 0
    sign = lambda mask: 1 - 2 * ((bits & mask) != 0)

    def rotate(flip, s, t):
        idx = bits ^ (flip * 2)
        c = np.cos(t)
        coeff = 1j * np.sin(t) * s
        # Each orbit is an involution. Update both rows before overwriting.
        for b, coef in ((a, coeff), (a.T, coeff.conj())):
            for start in range(0, len(a), 128):
                pos = bits[start : start + 128]
                pos = pos[pos < idx[pos]]
                rows = np.r_[pos, idx[pos]]
                b[rows] = c * b[rows] + coef[rows, None] * b[idx[rows]]

    rotate(prev | nxt, sign(prev) * sign(2 * here), np.pi / 4)
    rotate(prev | here, sign(prev) * sign(here), -np.pi * v / 8)


def dephase(a, m, i, p):
    col = 2 * 4 ** (m - i - 1)
    z = a.reshape(-1, 2, col, 4**i, 2, col)
    for k in (0, 1):
        z[:, k, :, :, 1 - k, :] *= 1 - 2 * p


def spectrum(a, untouched, twirled):
    bits = np.arange(len(a))
    key = np.zeros_like(bits)
    for i, (keep, twirl) in enumerate(zip(untouched, twirled)):
        q = bits // 4 ** (len(untouched) - 1 - i) % 4
        key = 4 * key + keep * (q == 3) + 2 * twirl * (q >= 2)
    groups = np.split(np.argsort(key), np.where(np.diff(np.sort(key)))[0] + 1)
    # Reject any off-block entries before using the symmetry.
    for i in range(0, len(a), 128):
        if np.any(a[i : i + 128][key[i : i + 128, None] != key[None, :]]):
            raise ArithmeticError("broken sector")
    y = np.zeros_like(a)
    h = err = neg = norm = 0.0
    smallest = 1.0
    for ids in groups:
        ix = np.ix_(ids, ids)
        block = a[ix]
        norm += np.linalg.norm(block - block.conj().T) ** 2
        e, q = eigh(block, driver="evr", check_finite=False)
        smallest = min(smallest, float(e[0]))
        neg -= float(e[e < 0].sum())
        ep = e[e > 0]
        h -= float(ep @ np.log(ep))
        z = (q * np.sqrt(np.clip(e, 0, None))) @ q.conj().T
        err += np.linalg.norm(z @ z - block) ** 2
        y[ix] = z
    info = {
        "max_block": max(map(len, groups)),
        "sectors": len(groups),
        "hermiticity": norm**0.5,
        "entropy": h,
        "min_eigenvalue": smallest,
        "negative_mass": neg,
        "root_residual": err**0.5,
        "trace_error": float(abs(a.trace() - 1)),
        "norm_error": float(abs(np.linalg.norm(y) - 1)),
    }
    assert (
        max(
            info[k]
            for k in ("negative_mass", "hermiticity", "root_residual", "trace_error", "norm_error")
        )
        < 1e-11
    ), info
    return y, info


def physical(a, m):
    # Rotate each pair from Bell to computational coordinates by sparse
    # butterflies, then sort the physical even words of the XOR embedding.
    d = len(a)
    b = a.copy()
    for side in (b, b.T):
        for k in range(m):
            stride = 4**k
            x = side.reshape(-1, 4, stride, d)
            assert np.shares_memory(x, b)
            for start in range(0, len(x), max(1, 128 // stride)):
                t = x[start : start + max(1, 128 // stride)]
                tmp = t[:, 0] - t[:, 2]
                t[:, 0] += t[:, 2]
                t[:, 2] = t[:, 1] - t[:, 3]
                t[:, 1] += t[:, 3]
                t[:, 3] = tmp
    bits = np.arange(len(a))
    perm = np.argsort(bits ^ (bits << 1))
    return b[np.ix_(perm, perm)] * (1 / len(a) ** 0.5)


def output(y, m, dest):
    z = physical(y, m)
    t = z.astype("complex64")
    error = float(np.linalg.norm(t - z))
    assert abs(np.linalg.norm(z) - 1) < 1e-11 and error < 5e-8
    if dest:
        np.save(dest, t)
    return error


def normdiff(a, b):
    return float(
        sum(np.linalg.norm(a[i : i + 128] - b[i : i + 128]) ** 2 for i in range(0, len(a), 128))
        ** 0.5
    )


def observe(case, D=5, export=True, check=None, limit=None):
    from .thirteen_phys import bc, window_data

    start = time.monotonic()
    n, v, p, events = design(case, D)
    assert n <= 13 and v == 0.5 and p in (0.5, 2e-6)
    m = n // 2
    loc = roots(case)
    if export:
        loc.mkdir(parents=True, exist_ok=True)
    a = initial(m, v)
    untouched = [True] * m
    twirled = [False] * m
    y, info = spectrum(a, untouched, twirled)
    h = info["entropy"]
    sigma = y.copy()
    if check:
        check(0, a, y, None)
    info["cast_error"] = output(y, m, loc / "0.npy" if export else None)
    rows = []
    archive = {
        "n": n,
        "v": v,
        "p": p,
        "D": D,
        "rows": rows,
        "schedule": hash_obj(events),
        "observer": "bell",
        "initial": info,
        "radius": ROOT_RADIUS,
    }
    if export:
        save(ref(case), archive)
    print(case, "initial", time.monotonic() - start, info, flush=True)
    for e in events[:limit]:
        j = e["j"]
        i = j // 2
        kick = e["op"] == "kick"
        partition = n // 2 - 1 if kick else j
        before = window_data(a, n, partition)
        overlap = kick and bool({partition, partition + 2}.intersection(range(j, j + 3)))
        delta = bc(a, n, partition) if overlap else 0.0
        if kick:
            for t in range(max(0, i - 1), min(m, i + 2)):
                untouched[t] = twirled[t] = False
            for mat in (a, y, sigma):
                pulse(mat, m, i, v)
            info = {
                "entropy": h,
                "root_covariance": "unitary",
                "trace_error": float(abs(a.trace() - 1)),
            }
        elif twirled[i]:
            info = {"entropy": h, "unchanged": True}
        else:
            dephase(a, m, i, p)
            twirled[i] = p == 0.5
            del y
            y, info = spectrum(a, untouched, twirled)
        if overlap:
            delta -= bc(a, n, partition)
        after = window_data(a, n, partition)
        gain = info["entropy"] - h
        h = info["entropy"]
        gap = normdiff(y, sigma)
        bound = envelope(p, e["k"])
        assert gap <= bound + 2 * ROOT_RADIUS
        r = dict(
            **{k: z for k, z in e.items() if k != "U"},
            partition_j=partition,
            **info,
            entropy_gain=gain,
            omitted=gap,
            omit_radius=2 * ROOT_RADIUS,
            envelope=bound,
        )
        for w in WIDTHS:
            loss = before[w] - after[w] + gain + delta
            if not kick:
                h2 = -p * np.log(p) - (1 - p) * np.log1p(-p)
                assert -LOSS_RADIUS <= loss <= h2 + LOSS_RADIUS
            r[f"L{w}"] = loss
            r[f"e{w}"] = LOSS_RADIUS
        if check:
            check(e["event"], a, y, r)
        if export:
            dest = loc / f"{e['event']}.npy"
            if info.get("unchanged"):
                other = loc / f"{e['event'] - 1}.npy"
                if dest.exists():
                    dest.unlink()
                os.link(other, dest)
                r["cast_error"] = rows[-1]["cast_error"]
            else:
                r["cast_error"] = output(y, m, dest)
        rows.append(r)
        if export:
            save(ref(case), archive)
        print(
            case,
            len(rows),
            round(time.monotonic() - start, 2),
            resource.getrusage(0).ru_maxrss / 2**20,
            info.get("max_block"),
            r["L4"],
            gap,
            flush=True,
        )
    return archive


if __name__ == "__main__":
    assert all(os.environ[k] == "1" for k in THREADS)
    for case in sys.argv[1:]:
        observe(case)
