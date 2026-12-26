"""Exact doubled spin parities for Z dephasing, diagonal parity for X. Swap of the two replicas is a signed permutation."""

import numpy as np
from scipy.linalg import svd
import os

mode = os.environ.get("AXIS", "Z")
assert mode in ("X", "Z")


def edge():
    return np.array([0]), np.array([0]), np.array([1.0])


site = (
    np.array([0, 1, 2, 3]) if mode == "Z" else np.array([0, 1, 1, 0]),
    np.array([0, 2, 1, 3]),
    np.ones(4),
)


def join(tag1, tag2):
    p, s, v = tag1
    q, t, w = tag2
    return (p[:, None] ^ q).ravel(), (s[:, None] * len(t) + t).ravel(), (v[:, None] * w).ravel()


def reduce_right(m, tags, cap, tol=1e-11):
    p, s, v = tags
    candidates = []
    # Diagonal parity blocks are reduced in exact replica-exchange eigenspaces.
    for d in ([0, 3] if mode == "Z" else [0, 1]):
        ii = np.where((p == d) & (s > np.arange(len(s))))[0]
        for sign in (1, -1):
            jj = np.where((p == d) & (s == np.arange(len(s))) & (v == sign))[0]
            h = len(ii)
            if h + len(jj) == 0:
                continue
            q = np.zeros((h + len(jj), len(p)))
            q[np.arange(h), ii] = 2**-0.5
            q[np.arange(h), s[ii]] = sign * v[ii] * 2**-0.5
            q[h + np.arange(len(jj)), jj] = 1
            _, w, r = svd(m @ q.T, full_matrices=False, check_finite=False)
            for a, b in zip(w, r @ q):
                if a > tol:
                    candidates.append((a, d, sign, b))
    if mode == "Z":
        # 01 and 10 have identical Schmidt values. Always keep the pair together.
        ii = np.where(p == 1)[0]
        if len(ii):
            _, w, r = svd(m[:, ii], full_matrices=False, check_finite=False)
            for a, b in zip(w, r):
                if a > tol:
                    c = np.zeros(len(p))
                    c[ii] = b
                    candidates.append((a, 1, 0, c))
    oddweight = float(os.getenv("ODD", "1")) if mode == "X" else 1.0
    candidates.sort(key=lambda t: -t[0] * (oddweight if t[2] == -1 else 1.0))
    cols = []
    par = []
    swap = []
    sig = []
    err = 0.0
    for w, d, sign, z in candidates:
        k = len(cols)
        if k + (1 if sign else 2) > cap:
            err += w * w * (1 if sign else 2)
            continue
        if sign:
            cols.append(z)
            par.append(d)
            swap.append(k)
            sig.append(sign)
        else:
            cols.extend([z, z[s] * v])
            par.extend([1, 2])
            swap.extend([k + 1, k])
            sig.extend([1, 1])
    q = np.array(cols)
    return m @ q.T, q, (np.array(par), np.array(swap), np.array(sig)), float(np.sqrt(err))
