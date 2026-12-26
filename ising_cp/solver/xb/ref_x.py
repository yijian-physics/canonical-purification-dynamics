"""Standalone OBC critical TFIM square-root oracle for independent X noise.

Use single-threaded BLAS. This is an exact small-system grader, exponential in N.
Input MPO tensors use left, [ket,bra] in 00,01,10,11 order, right.
Site 0 is most significant. Partial channels are specified by a list of sites.
"""

from __future__ import annotations
import argparse, json
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

HAD = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
HH = np.kron(HAD, HAD)


def flip_ground(n):
    """P=+ sector in X basis. Representatives have site 0 equal to 0."""
    m = 1 << (n - 1)
    x = np.arange(m)
    domain_walls = np.bitwise_count((x >> 1) ^ x).astype(int)
    diag = 2 * domain_walls - (n - 1)
    ham = sp.diags(diag, dtype=float, format="csr")
    for k in range(n):
        # Flipping the anchor changes representatives to complements.
        mask = (1 << k) if k < n - 1 else (m - 1)
        ham += sp.csr_matrix((-np.ones(m), (x, x ^ mask)), shape=(m, m))
    e, v = eigsh(ham, 1, which="SA", v0=np.ones(m), tol=5e-15)
    v = v.ravel()
    if v.sum() < 0:
        v = -v
    assert la.norm(ham @ v - e[0] * v) < 1e-10 and v.min() > -1e-13
    theory = -sum(2 * np.sin((2 * k - 1) * np.pi / (4 * n + 2)) for k in range(1, n + 1))
    assert abs(theory - e[0]) < 1e-10
    return e[0], v / np.sqrt(2)


def block_density(a, n, parity, p=0.25, sites=None):
    """One parity block. Inputs are real, positive Ising ground-state amplitudes."""
    if sites is None:
        sites = list(range(n))
    assert all(0 <= j < n for j in sites) and len(set(sites)) == len(sites)
    mask = sum(1 << (n - 1 - j) for j in sites)
    w = np.bitwise_count(np.arange(len(a)) & mask)
    q = 1 - 2 * p
    c = q**w + parity * q ** (len(sites) - w)
    m = len(a)
    z = np.empty((m, m), dtype=float, order="F")
    idx = np.arange(m)
    for i in range(0, m, 64):
        s = slice(i, i + 64)
        z[:, s] = a[:, None] * a[None, s] * c[idx[:, None] ^ idx[None, s]]
    return z


def exact_root(n=12, p=0.25, sites=None, cache=None):
    energy, a = flip_ground(n)
    m = len(a)
    shape = (2, m, m)
    roots = (
        np.empty(shape)
        if cache is None
        else np.lib.format.open_memmap(cache, "w+", dtype=np.float64, shape=shape)
    )
    report = dict(n=n, p=p, sites=sites, energy=float(energy), sectors=[])
    for b, parity in enumerate([1, -1]):
        z = block_density(a, n, parity, p, sites)
        prob = float(np.trace(z))
        purity = float(np.einsum("ij,ij->", z, z))
        d, u = la.eigh(z, overwrite_a=True, driver="evd", check_finite=False)
        del z
        report["sectors"].append(
            dict(
                weight=prob,
                purity=purity,
                min_eig=float(d[0]),
                max_eig=float(d[-1]),
                rank_1e14=int((d > 1e-14).sum()),
            )
        )
        assert d[0] > -1e-11
        # Zero small numerical eigenvalues when the rank is analytically bounded.
        if sites is not None and len(sites) < n:
            r = (1 << (len(sites) - 1)) if sites else (1 - b)
            assert abs(d[:-r]).max(initial=0) < 1e-11 if r else abs(d).max() < 1e-11
            d[: m - r] = 0.0
        u *= np.maximum(0.0, d) ** 0.25
        np.matmul(u, u.T, out=roots[b])
        del d, u
    report["purity"] = sum(x["purity"] for x in report["sectors"])
    report["trace"] = float(np.einsum("bij,bij->", roots, roots))
    assert abs(report["trace"] - 1) < 1e-10
    if cache is not None:
        roots.flush()
    return roots, report


def _halves(y):
    n = len(y)
    k = n // 2
    half = []
    for side, part in enumerate([y[:k], y[k:]]):
        x = np.ones((1, 1, 1, part[0].shape[0]))
        x = x.reshape(1, 1, -1, 1) * np.eye(part[0].shape[0])
        for t in part:
            s = np.einsum("st,atb->asb", HH, t).reshape(len(t), 2, 2, -1)
            z = np.tensordot(x, s, axes=([-1], [0])).transpose(0, 3, 1, 4, 2, 5)
            x = z.reshape(2 * len(x), 2 * len(x), z.shape[4], z.shape[5])
        half.append(x[:, :, 0, :] if not side else x[:, :, :, 0])
    return half


def score(y, roots, neg=False):
    """Signed root distance without constructing the full dense candidate.

    Optional neg=True reports negative weight of the Hermitian, parity-pinched
    real part, a lower bound on distance to the positive cone.
    """
    left, right = _halves(y)
    nh, nl = len(left), len(right)
    m = (nh // 2) * nl
    assert roots.shape == (2, m, m)
    r = right.reshape(nl**2, -1).T
    ss = norm = im = 0.0
    ov = 0j
    odd = 0.0
    for i in range(nh // 2):
        # upper and reversed lower rows. Reverse both rows and columns for
        # the complement of the high and low spin strings.
        h = (left[[i, nh - 1 - i]].reshape(2 * nh, -1) @ r).reshape(2, nh, nl, nl)
        h = h.transpose(0, 2, 1, 3).reshape(2, nl, 2 * m)
        A = h[0]
        B = h[1, ::-1, ::-1]
        odd += 0.5 * la.norm(A - B) ** 2
        eq = 0.5 * (A + B)
        pm = roots[:, i * nl : (i + 1) * nl, :]
        same = (pm[0] + pm[1]) * 0.5
        diff = (pm[0] - pm[1]) * 0.5
        target = np.concatenate([same, diff[:, ::-1]], axis=1)
        ss += la.norm(A - target) ** 2 + la.norm(B - target) ** 2
        ov += 2 * np.vdot(target, eq)
        norm += la.norm(h) ** 2
        im += la.norm(h.imag) ** 2
    ans = dict(
        err=float(np.sqrt(ss)),
        norm=float(np.sqrt(norm)),
        overlap=float(ov.real),
        overlap_im=float(ov.imag),
        odd_norm=float(np.sqrt(odd)),
        imag_norm=float(np.sqrt(im)),
    )
    if neg:
        nsq = 0.0
        minimum = 0.0
        asq = 0.0
        for sign in (1, -1):
            pinched = np.empty((m, m), dtype=float, order="F")
            for i in range(nh // 2):
                h = (left[[i, nh - 1 - i]].reshape(2 * nh, -1) @ r).reshape(2, nh, nl, nl)
                h = h.transpose(0, 2, 1, 3).reshape(2, nl, 2 * m)
                eq = 0.5 * (h[0] + h[1, ::-1, ::-1]).real
                pinched[i * nl : (i + 1) * nl] = eq[:, :m] + sign * eq[:, m:][:, ::-1]
            asq += 0.25 * la.norm(pinched - pinched.T) ** 2
            pinched += pinched.T
            pinched *= 0.5
            ev = la.eigvalsh(pinched, overwrite_a=True, check_finite=False, driver="evd")
            del pinched
            minimum = min(minimum, ev[0])
            nsq += la.norm(ev[ev < 0]) ** 2
        ans.update(
            neg_lower=float(np.sqrt(nsq)),
            pinched_min_eig=float(minimum),
            real_pinched_skew=float(np.sqrt(asq)),
        )
    return ans


def read_y(path):
    with np.load(path, allow_pickle=False) as f:
        names = [k for k in f if k.startswith("arr_")]
        return [f["arr_" + str(i)] for i in range(len(names))]


if __name__ == "__main__":
    ps = argparse.ArgumentParser()
    ps.add_argument("-n", type=int, default=12)
    ps.add_argument("--p", type=float, default=0.25)
    ps.add_argument("--sites", type=int, nargs="+")
    ps.add_argument("--cache", help="write .npy cache")
    ps.add_argument("--load", help="existing .npy cache, ensure N, p and sites match")
    ps.add_argument("--neg", action="store_true")
    ps.add_argument("--y", nargs="+", default=[])
    args = ps.parse_args()
    if args.load:
        roots = np.load(args.load, mmap_mode="r")
    else:
        roots, rep = exact_root(args.n, args.p, args.sites, args.cache)
        print(json.dumps(rep), flush=True)
    for path in args.y:
        print(json.dumps(dict(path=path, **score(read_y(path), roots, neg=args.neg))), flush=True)
