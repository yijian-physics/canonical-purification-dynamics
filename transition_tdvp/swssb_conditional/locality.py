"""Exact one-channel locality diagnostics on finite SWSSB rings."""

import argparse
import csv
import gzip
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import entr
from scipy.sparse.linalg import expm_multiply

from ..local_lift_comparison.core import fit_unfolded
from ..local_lift_comparison.ring import event
from ..swssb import _generator

RATES = (0.05, 0.15, 0.30, 0.44, 0.80, 1.0)
TIMES = (0.0, 0.125, 0.5, 2.0, 8.0, 32.0, 64.0)
OUT = Path(__file__).parent / "results"


def population(n, prep):
    words = np.arange(1 << n, dtype=np.int64)
    if prep == "uniform":
        mask = parity(n) == 1
    elif prep == "pairs" and n % 2 == 0:
        mask = np.ones(len(words), bool)
        for bit in range(0, n, 2):
            mask &= ((words >> bit) ^ (words >> (bit + 1))) & 1 == 0
    else:
        raise ValueError(
            "expected uniform odd or independent even dimers on an even ring"
        )
    return mask.astype(float) / np.count_nonzero(mask)


@lru_cache(maxsize=8)
def parity(n):
    p = np.zeros(1 << n, dtype=bool)
    for j in range(n):
        p[1 << j : 2 << j] = ~p[: 1 << j]
    return p


@lru_cache(maxsize=4)
def orbits(n, prep):
    """Lump by translations preserving the preparation (two sites for the dimers)."""
    p = population(n, prep)
    words = np.flatnonzero(parity(n) == (prep == "uniform"))
    stride = 1 if prep == "uniform" else 2
    rep = w = words
    for _ in range(n // stride - 1):
        w = ((w << stride) & ((1 << n) - 1)) | (w >> (n - stride))
        rep = np.minimum(rep, w)
    reps, index, counts = np.unique(rep, return_inverse=True, return_counts=True)
    table = np.full(1 << n, -1)
    table[words] = index
    return words, reps, table, counts, np.bincount(index, weights=p[words])


def references(n, alpha, prep, times):
    words, reps, table, counts, masses = orbits(n, prep)
    generator = _generator(n, alpha, reps, table)
    previous = 0.0
    for t in times:
        if t < previous:
            raise ValueError("reference times must increase")
        if t > previous:
            masses = expm_multiply((t - previous) * generator, masses)
        p = np.zeros(1 << n)
        p[words] = (masses / counts)[table[words]]
        if min(p) < -1e-13 or abs(sum(masses) - 1) > 1e-11:
            raise ArithmeticError("invalid reference population")
        yield np.maximum(p, 0.0)
        previous = t


def layout(n, center, r):
    if 3 + 2 * r > n or r < 0:
        raise ValueError("invalid symmetric buffer")
    support = [(center + j) % n for j in (-1, 0, 1)]
    buf = [(center + j) % n for j in range(-1 - r, -1)] + [
        (center + j) % n for j in range(2, 2 + r)
    ]
    # The outermost adjacent sites lead the exterior, for the traced-endpoint CMI.
    edge = list(dict.fromkeys([(center - 2 - r) % n, (center + 2 + r) % n]))
    edge = [j for j in edge if j not in support + buf]
    rest = [j for j in range(n) if j not in support + buf + edge]
    return support + buf + edge + rest, len(edge)


def arranged(p, n, center, r):
    order, edge = layout(n, center, r)
    v = p.reshape((2,) * n).transpose(order).reshape(8, 4**r, -1)
    return v, edge


def cmi(joint):
    """I(S:E|B) and I(S:E|B,Q_S), for a joint probability array (S,B,E)."""

    def weighted_cmi(p):
        # Works for unnormalized blocks because their four mass terms cancel.
        return float(
            entr(p.sum(axis=2)).sum()
            + entr(p.sum(axis=0)).sum()
            - entr(p.sum(axis=(0, 2))).sum()
            - entr(p).sum()
        )

    return max(0.0, weighted_cmi(joint)), max(
        0.0, sum(weighted_cmi(joint[parity(3) == q]) for q in (0, 1))
    )


def controlled(x, y, other=None):
    """Positive minimal-plane transport for each buffer/parity block; identity off plane."""
    out = np.array(x if other is None else other, copy=True)
    for q in (0, 1):
        mask = parity(3) == q
        a = np.sqrt(np.einsum("sbe,sbe->bs", x[mask], x[mask]))
        b = np.sqrt(np.einsum("sbe,sbe->bs", y[mask], y[mask]))
        den = np.linalg.norm(a, axis=1, keepdims=True)
        a /= np.where(den > 0, den, 1)
        den = np.linalg.norm(b, axis=1, keepdims=True)
        b /= np.where(den > 0, den, 1)
        k = b[:, :, None] * a[:, None, :] - a[:, :, None] * b[:, None, :]
        rot = np.eye(4) + k + (k @ k) / (1 + np.sum(a * b, axis=1))[:, None, None]
        out[mask] = (rot @ out[mask].transpose(1, 0, 2)).transpose(1, 0, 2)
    return out


def optimal(x, y, other=None):
    """Apply the exact orthogonal Procrustes optimizer on the row site. Resolve null ties toward identity."""
    z = x if other is None else other
    if np.array_equal(x, y):
        return z.copy()
    if 2 * x.shape[1] < x.shape[0]:
        basis, _ = np.linalg.qr(np.column_stack((x, y)), mode="reduced")
        a, b, zz = basis.T @ x, basis.T @ y, basis.T @ z
    else:
        basis = None
        a, b, zz = x, y, z
    u, d, vh = np.linalg.svd(b @ a.T, full_matrices=False)
    k = np.count_nonzero(d > np.finfo(float).eps * len(d) * d[0])
    rotation = u[:, :k] @ vh[:k]
    if k < len(d):
        u0, v0 = u[:, k:], vh[k:].T
        left, _, right = np.linalg.svd(u0.T @ v0, full_matrices=False)
        rotation += u0 @ (left @ right) @ v0.T
    return rotation @ zz if basis is None else z + basis @ (rotation @ zz - zz)


def original(x, y, edge, other=None):
    """Marginal-root fit on the same active region plus one extra fitting site on either side."""
    dim = x.shape[0]
    size = 1 << edge

    def unfold(a):
        marg = np.sum(a.reshape(dim, size, -1) ** 2, axis=2)
        return np.sqrt(np.where(marg > 2e-15 * marg.max(), marg, 0.0))

    gate = fit_unfolded(unfold(x), unfold(y))
    z = x if other is None else other
    return gate.act(z[None, :, :])[0]


def controlled_oracle(transported, target):
    """Optimal buffer- and parity-preserving gate with exact global training data."""
    squared = 0.0
    for q in (0, 1):
        mask = parity(3) == q
        a, b = (v[mask].transpose(1, 0, 2) for v in (transported, target))
        u, _, vh = np.linalg.svd(b @ a.transpose(0, 2, 1), full_matrices=False)
        delta = (u @ vh) @ a - b
        squared += np.minimum(
            np.sum(delta**2, axis=(1, 2)), np.sum((a - b) ** 2, axis=(1, 2))
        ).sum()
    return np.sqrt(squared)


def one_site_cmi(p, n, center, r):
    """Full-exterior CMI for one central site, with r neighbors on either side."""
    sites = [center] + [(center + j) % n for j in range(-r, r + 1) if j]
    rest = [j for j in range(n) if j not in sites]
    joint = p.reshape((2,) * n).transpose(sites + rest).reshape(2, 4**r, -1).sum(axis=2)
    # Knowing both B and E determines the remaining central bit by global parity.
    return max(0.0, float(entr(joint).sum() - entr(joint.sum(axis=0)).sum()))


def collar_measures(p, n, center, r, alpha, h):
    """Loss for a finite added collar using only its marginal before and after the channel."""
    order, _ = layout(n, center, r)
    sb = order[: 3 + 2 * r]
    exterior = []
    losses = []
    for depth in (1, 2):
        for j in ((center - 1 - r - depth) % n, (center + 1 + r + depth) % n):
            if j not in sb + exterior:
                exterior.append(j)
        rest = [j for j in order if j not in sb + exterior]
        region = p.reshape((2,) * n).transpose(sb + exterior + rest)
        pre = region.reshape(8, 4**r, 1 << len(exterior), -1).sum(axis=3)
        post = (event(alpha, h) @ pre.reshape(8, -1)).reshape(pre.shape)
        ordinary, _ = cmi(pre)
        new, _ = cmi(post)
        losses.append(max(0.0, ordinary - new))
    return dict(collar1_loss=losses[0], collar2_loss=losses[1])


def local_case(p, n, center, r, alpha, h):
    v, edge = arranged(p, n, center, r)
    noisy = (event(alpha, h) @ v.reshape(8, -1)).reshape(v.shape)
    x, y = np.sqrt(v), np.sqrt(np.maximum(0.0, noisy))
    ordinary, conditioned = cmi(v)
    post, post_conditioned = cmi(noisy)
    endpoint, _ = cmi(v.reshape(8, 4**r, 1 << edge, -1).sum(axis=3))
    transported = controlled(x, y)
    lift = np.linalg.norm(transported - y)
    a, b = x.reshape(8 * 4**r, -1), y.reshape(8 * 4**r, -1)
    fit = np.linalg.norm(original(a, b, edge) - b)
    # Pre-align with a feasible orthogonal gate to stabilize nearly null
    # singular subspaces; the optimum over supported gates is invariant.
    oracle = min(lift, np.linalg.norm(optimal(transported.reshape(a.shape), b) - b))
    if oracle > min(fit, lift) + 1e-10:
        raise ArithmeticError(
            f"supported floor {oracle} exceeded a candidate: {n=} {center=} {r=} {alpha=} {fit=} {lift=}"
        )
    return dict(
        cmi=ordinary,
        one_site_cmi=one_site_cmi(p, n, center, r),
        parity_cmi=conditioned,
        post_cmi=post,
        post_parity_cmi=post_conditioned,
        cmi_loss=max(0.0, ordinary - post),
        endpoint_cmi=endpoint,
        controlled=lift,
        optimal=oracle,
        controlled_optimal=controlled_oracle(transported, y),
        procrustes=fit,
        root_motion=np.linalg.norm(x - y),
        **collar_measures(p, n, center, r, alpha, h),
    )


def study(n, times=TIMES, rates=RATES, exposures=(0.125,)):
    for prep in ("uniform", "pairs"):
        for alpha in rates:
            for t, p in zip(times, references(n, alpha, prep, times)):
                centers = (1,) if prep == "uniform" else (1, 2)
                for center in centers:
                    for h in exposures:
                        for r in range((n - 3) // 2 + 1):
                            yield dict(
                                n=n,
                                alpha=alpha,
                                prep=prep,
                                t=t,
                                center=center,
                                exposure=h,
                                buffer=r,
                                **local_case(p, n, center, r, alpha, h),
                            )


def write(path, rows):
    rows = iter(rows)
    first = next(rows)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, nargs="+", default=[10, 14])
    parser.add_argument("--times", type=float, nargs="+", default=TIMES)
    parser.add_argument("--exposures", type=float, nargs="+", default=[0.125])
    args = parser.parse_args()
    tag = "" if tuple(args.exposures) == (0.125,) else "exposure_"
    for n in args.n:
        write(
            OUT / f"locality_{tag}n{n}.csv.gz",
            study(n, times=args.times, exposures=args.exposures),
        )
        print("Measured exact localities at", n, "sites", flush=True)
