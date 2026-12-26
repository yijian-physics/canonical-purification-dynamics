"""Independent reference observables for the open critical Ising chain, -XX-Z.
Single-site X random-unitary noise, independent probabilities per site.
No use of solver code. Tensor order is (left, physical [times reference], right).
"""

import numpy as np
from pathlib import Path

I = np.eye(2)
X = I[::-1]
Z = np.diag([1.0, -1.0])


def loadpsi(n, d=12, folder=None):
    folder = Path(folder) if folder else Path(__file__).resolve().parent
    with np.load(folder / f"cpcheck_{n}_{d}.npz") as f:
        return [f[f"arr_{i}"] for i in range(n)]


def covariance(n):
    U, _, V = np.linalg.svd(np.eye(n) - np.eye(n, k=-1))
    return U @ V


def gswindow(g, s, m):
    """Gaussian reduced density of a contiguous block in the even ground state."""
    u, d, v = np.linalg.svd(g[s : s + m, s : s + m])
    h = 1 << m
    b = np.arange(h)
    shift = np.array([1 << (m - 1 - i) for i in range(m)])
    signs = 1.0 - 2 * ((b[None, :] & shift[:, None]) != 0)
    jw = np.r_[np.ones((1, h)), np.cumprod(signs, axis=0)]
    a = np.eye(h)
    # Multiply by (1 - i d_k gamma_X,k gamma_Y,k)/2 using row permutations.
    for k in range(m):
        t = np.zeros_like(a)
        for j in range(m):
            t += (-v[k, j] * jw[j + 1])[:, None] * a[b ^ shift[j]]
        r = np.zeros_like(a)
        for j in range(m):
            r += (u[j, k] * jw[j])[:, None] * t[b ^ shift[j]]
        a = (a + d[k] * r) * 0.5
    return (a + a.T) * 0.5


def transfer(e, t, op=None):
    v = t if op is None else np.einsum("st,atb->asb", op, t)
    return sum(t[:, j].conj().T @ e @ v[:, j] for j in range(t.shape[1]))


def environments(a):
    l = [np.ones((1, 1))]
    r = [np.ones((1, 1))]
    for t in a:
        l.append(transfer(l[-1], t))
    for t in a[::-1]:
        r.append(transfer(r[-1], t.transpose(2, 1, 0)))
    return l, r[::-1]


def mpswindow(a, s, m, env):
    l, r = env
    t = a[s]
    for b in a[s + 1 : s + m]:
        t = (t.reshape(-1, t.shape[-1]) @ b.reshape(len(b), -1)).reshape(len(t), -1, b.shape[-1])
    u = np.einsum("ab,bsc,dc->asd", l[s], t, r[s + m], optimize=True)
    z = t.conj().transpose(1, 0, 2).reshape(1 << m, -1)
    b = u.transpose(1, 0, 2).reshape(1 << m, -1) @ z.T
    return (b + b.T.conj()) * 0.5 / l[-1].item()


def root(b):
    w, v = np.linalg.eigh((b + b.T.conj()) * 0.5)
    if min(w) < -1.0e-8:
        raise ArithmeticError("reference state indefinite")
    return (v * np.sqrt(w.clip(0))) @ v.T.conj()


def brackets(b, probs, jlist):
    """Return lower and upper bounds on Tr sqrt(rho) X_j sqrt(rho) X_j."""
    m = len(probs)
    h = 1 << m
    ix = np.arange(h)
    shift = 1 << (m - 1 - np.arange(m))
    mask = ix[:, None] ^ ix
    # X-string means Tr[rho X_S] on contiguous block, in big endian.
    mu = b[ix[None, :], mask].sum(axis=1).real
    w = np.ones(h)
    rho = b.copy()
    for p, t in zip(probs, shift):
        w *= np.where(ix & t, p, 1 - p)
        if not p:
            continue
        rho = (1 - p) * rho + p * rho[np.ix_(ix ^ t, ix ^ t)]
    Y = root(rho)
    active = np.flatnonzero(w > 0)
    wt = np.sqrt(w[active, None] * w[None, active])
    diff = mask[np.ix_(active, active)]
    gram = mu[diff] * wt
    a, v = np.linalg.eigh(gram)
    # Lower bound drops pairs involving nearly null eigenvalues, all nonnegative.
    good = a > 5.0e-14
    inv = v[:, good] * a[good] ** (-0.25)
    out = {}
    for j in jlist:
        q = ix ^ shift[j]
        hi = np.vdot(Y, Y[np.ix_(q, q)]).real
        beam = mu[diff ^ shift[j]] * wt
        lo = np.linalg.norm(inv.T @ beam @ inv) ** 2
        out[j] = (float(lo), float(hi))
    return out


def linear(a, env, pairs):
    l, r = env
    n = len(a)
    doubled = a[0].shape[1] == 4
    norm = float(l[-1].item().real)

    def expectation(x, i):
        return float(np.einsum("ab,ab->", x, r[i]).real / norm)

    z = np.kron(Z, I) if doubled else Z
    x = np.kron(X, I) if doubled else X
    mz = np.array([expectation(transfer(l[i], t, z), i + 1) for i, t in enumerate(a)])
    cc = []
    for i, j in pairs:
        e = transfer(l[i], a[i], x)
        for k in range(i + 1, j):
            e = transfer(e, a[k])
        cc.append(expectation(transfer(e, a[j], x), j + 1))
    rr = None
    if doubled:
        rr = np.array(
            [expectation(transfer(l[i], t, np.kron(X, X)), i + 1) for i, t in enumerate(a)]
        )
    return norm, mz, np.array(cc), rr


def density(psi, probs):
    """Exact physical trajectory MPO of the supplied input."""
    for t, p in zip(psi, probs):
        z = np.einsum("asb,ctd->acstbd", t, t.conj()).reshape(len(t) ** 2, 4, -1)
        yield (1 - p) * z + p * z[:, ::-1]


def hs(y, psi, probs, purity):
    """Density overlap, with optional purity and relative Hilbert-Schmidt distance."""
    norm = environments(y)[0][-1].item().real
    e = np.ones((1, 1))
    f = np.ones((1, 1, 1))
    for a, b in zip(density(psi, probs), y):
        e = transfer(e, a)
        u = b.reshape(len(b), 2, 2, -1)
        right = u.shape[-1]
        # f[m,a,b] A*[m,x,y,M] B[a,x,z,A] B*[b,y,z,B].
        tmp = np.einsum("mab,axzi->mbxzi", f, u, optimize=True)
        tmp = np.einsum("mbxzi,byzj->mxyij", tmp, u.conj(), optimize=True)
        f = a.conj().reshape(-1, a.shape[-1]).T @ tmp.reshape(-1, right**2)
        f = f.reshape(a.shape[-1], right, right)
    ref = e.item().real
    cross = f.item().real / norm
    out = {
        "purity_ref": float(ref),
        "overlap_HS": float(cross),
        "overlap_HS_over_ref": float(cross / ref),
    }
    if purity:
        # Explicit vectorized local tensors for rho = Y Y†.
        g = np.ones((1, 1))
        for t in y:
            l, _, r = t.shape
            u = t.reshape(l, 2, 2, r).transpose(1, 0, 3, 2)
            k = np.zeros((r * r, r * r), dtype=np.result_type(t, g))
            for a in u:
                for b in u:
                    z = np.einsum("aiz,bjz->abij", a, b.conj()).reshape(l * l, r * r)
                    k += z.conj().T @ g @ z
            g = k
        pp = g.item().real / norm**2
        out.update(
            purity_Y=float(pp), rel_HS=float(np.sqrt(max(0.0, ref + pp - 2 * cross) / ref))
        )
    return out


def audit(y, p=0.25, psi=None, width=6, purity=False, sites=None, overlap=False):
    """Return JSON-compatible diagnostics. Pass p as a scalar or N-vector of net flip probabilities.
    If psi is absent use the exact critical GS. If supplied, use that prepared MPS.
    Set width=0 to skip affinity bounds; sites selects the sites to bracket. Purity requires psi.
    """
    n = len(y)
    if n < 4:
        raise ValueError("at least 4 sites required")
    probs = np.broadcast_to(np.asarray(p, float), (n,))
    if not np.all((0 <= probs) & (probs <= 1)):
        raise ValueError("invalid flip probabilities")
    pairs = [(i, i + 1) for i in range(n - 1)] + [(n // 4, n - 1 - n // 4), (0, n - 1)]
    norm, z, xx, rr = linear(y, environments(y), pairs)
    if psi is None:
        g = covariance(n)
        z0 = np.diag(g)
        x0 = np.array([np.linalg.det(-g[a + 1 : b + 1, a:b]) for a, b in pairs])
    else:
        env = environments(psi)
        refnorm, z0, x0, _ = linear(psi, env, pairs)
        if abs(refnorm - 1) > 1.0e-7:
            raise ValueError("normalize input MPS")
    z0 = z0 * (1 - 2 * probs)
    e = -(z.sum() + xx[:-2].sum()) / n
    e0 = -(z0.sum() + x0[:-2].sum()) / n
    diag = dict(
        n=n,
        norm2=norm,
        e=float(e),
        e_ref=float(e0),
        e_abs=float(abs(e - e0)),
        z=z.tolist(),
        z_ref=z0.tolist(),
        z_max=float(abs(z - z0).max()),
        xx_pairs=pairs,
        xx=xx.tolist(),
        xx_ref=x0.tolist(),
        xx_nn_max=float(abs(xx[:-2] - x0[:-2]).max()),
        xx_far_max=float(abs(xx[-2:] - x0[-2:]).max()),
        R=rr.tolist(),
    )
    if width:
        m = min(width, n)
        groups = {}
        for j in (range(n) if sites is None else sites):
            s = min(n - m, max(0, j - m // 2))
            groups.setdefault(s, []).append(j - s)
        vals = []
        for s, js in groups.items():
            b = gswindow(g, s, m) if psi is None else mpswindow(psi, s, m, env)
            for k, (lo, hi) in brackets(b, probs[s : s + m], js).items():
                j = int(k + s)
                vals.append(
                    dict(
                        j=j,
                        lo=lo,
                        hi=hi,
                        R=float(rr[j]),
                        violation=float(max(0.0, lo - rr[j], rr[j] - hi)),
                    )
                )
        diag.update(R_brackets=vals, R_violation=max((r["violation"] for r in vals), default=0.0))
    if purity or overlap:
        if psi is None:
            raise ValueError("psi required for density overlap")
        diag.update(hs(y, psi, probs, purity))
    return diag
