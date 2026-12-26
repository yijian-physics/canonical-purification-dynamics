"""Window-projected S-II-P. Real Hermitian, parity-symmetric, qubits."""

from core import *
from suffix import Suffix
from scipy.sparse.linalg import LinearOperator, minres
from scipy.linalg import svd
from labels import *


def physical(t):
    return t


def pauli(t):
    return t


def norm(x):
    return np.linalg.norm(x)


def ptrans(t, inv=False):
    return t


def inputs(n, D=12):
    if n > 12:
        t, e = mps(n, D)
        return [x.copy() for x in t]
    ix, v, _ = ground(n)
    z = np.zeros(2**n)
    z[ix] = v
    r = []
    for j in range(n - 1):
        u, w, v = svd(z.reshape(-1, 2 ** (n - 1 - j)), full_matrices=False, check_finite=False)
        k = min(20, sum(w > 1e-12))
        r.append(u[:, :k].reshape(-1, 2, k))
        z = w[:k, None] * v[:k]
    r.append(z.reshape(-1, 2, 1))
    return r


def start(n, cap, D=12):
    psi = inputs(n, D)
    # left isometries, followed by symmetry-resolved right compression
    for j in range(n - 1):
        q, r = np.linalg.qr(psi[j].reshape(-1, psi[j].shape[2]))
        psi[j] = q.reshape(-1, 2, q.shape[1])
        psi[j + 1] = np.tensordot(r, psi[j + 1], axes=1)
    y = [None] * n
    lab = [None] * (n + 1)
    lab[0] = lab[n] = edge()
    m = np.ones((1, 1))
    for j in reversed(range(n)):
        u = psi[j]
        b = np.einsum("aib,cjd->acijbd", u, u).reshape(len(u) ** 2, 4, -1)
        t = pauli(b @ m)
        if j:
            tags = join(site, lab[j + 1])
            m, r, lab[j], _ = reduce_right(t.reshape(len(t), -1), tags, cap)
            y[j] = r.reshape(len(r), 4, -1)
        else:
            t *= site[0][:, None] == lab[1][0]
            er = np.sqrt(max(0.0, 2 - 2 * norm(t)))
            y[j] = t / norm(t)
    return y, lab, er


def eye_env():
    return np.ones((1, 1, 1))


def propagate(e, t, scale=True):
    # e[i,a,b] = Tr(L_i^T L_a L_b)
    t = physical(t).reshape(len(t), 2, 2, -1)
    l, _, _, r = t.shape
    tmp = (e.reshape(-1, l) @ t.reshape(l, -1)).reshape(l, l, 2, 2, r)
    tmp = tmp.transpose(0, 3, 4, 1, 2).reshape(-1, 2 * l) @ t.swapaxes(1, 2).reshape(2 * l, -1)
    tmp = tmp.reshape(l, 2, r, 2, r).transpose(0, 3, 1, 4, 2).reshape(4 * l, -1)
    f = (t.reshape(4 * l, r).T @ tmp).reshape(r, r, r)
    return f / norm(f) if scale else f


def matrix(t):
    h = t.ndim - 2
    d = 1 << h
    s = t.reshape([len(t)] + [2, 2] * h + [-1])
    return s.transpose(
        [0] + list(range(1, 2 * h, 2)) + list(range(2, 2 * h + 1, 2)) + [2 * h + 1]
    ).reshape(len(t), d, d, -1)


def back(x):
    h = int(np.log2(x.shape[1]))
    idx = [i for j in range(1, h + 1) for i in (j, j + h)]
    return (
        x.reshape([len(x)] + [2] * 2 * h + [-1])
        .transpose([0] + idx + [2 * h + 1])
        .reshape([len(x)] + [4] * h + [-1])
    )


def pack_left(e, a):
    l, d, _, r = a.shape
    return (
        (e.transpose(0, 2, 1).reshape(l * l, l) @ a.reshape(l, -1))
        .reshape(l, l, d, d, r)
        .transpose(0, 2, 1, 4, 3)
        .reshape(l * d, -1)
    )


def pack_right(f, b):
    l, d, _, r = b.shape
    return (
        (b.reshape(-1, r) @ f.transpose(2, 1, 0).reshape(r, r * r))
        .reshape(l, d, d, r, r)
        .transpose(0, 3, 1, 2, 4)
        .reshape(-1, d * r)
    )


def step(old, lab, j, lo, E, F, pa, p, seed=1.0, goal=None, relax=1.0):
    h = old.ndim - 2
    d = 1 << h
    L, R = len(E), len(F)
    a = matrix(ptrans(old, True))
    flip = np.arange(d) ^ (1 << (h - 1 - j + lo))
    pl, sl, vl = lab[lo]
    pr, sr, vr = lab[lo + h]
    mask = vl[:, None, None, None] * vr[None, None, None, :]

    def transpose(b):
        if mode == "X":
            return b.swapaxes(1, 2) * mask
        return b[sl][:, :, :, sr].swapaxes(1, 2) * mask

    def sym(b):
        return (b + transpose(b)) * 0.5

    def times(z):
        u, w = pack_left(E, z), pack_right(F, z)
        return (u @ w).reshape(z.shape)

    if goal is not None:
        target = goal
        z = a.copy()
    elif mode == "X":
        lhs = times(a)
        target = (1 - p) * lhs + p * lhs[:, flip][:, :, flip]
        z = np.sqrt(1 - p) * a + seed * np.sqrt(p) * a[:, flip][:, :, flip]
    else:
        # Kraus Gram seed for nonzero expectation of Z on the incoming root.
        ss = 1 - 2 * ((np.arange(d) >> (h - 1 - j + lo)) & 1)
        b = ss[None, :, None, None]
        c = ss[None, None, :, None]
        lhs = times(a)
        target = ((1 - p) + p * b * c) * lhs
        m = np.vdot(a, b * a) / np.vdot(a, a)
        det = np.sqrt(max(p * (1 - p) * (1 - m * m), 1e-16))
        z = a * (
            (1 - p) * (p + det) + seed * (p * (1 - p + det) * b * c - p * (1 - p) * m * (b + c))
        )
    target = sym(target)
    z = sym(z)
    z /= norm(z)
    trace = []
    fastpath = mode == "Z" and os.getenv("FAST", "1") != "0"
    if fastpath:
        import fast

        how = fast.plan(pl, pr, d, F)
    for k in range(pa.steps):
        u = pack_left(E, z)

        def left(v):
            return (u @ pack_right(F, v)).reshape(z.shape)

        if fastpath:
            left = fast.build(u, how, d)
        c = left(z)
        # Match the scale of the two sides along z before the normalized update.
        # At the positive solution this scalar tends to one.
        radial = goal is not None and os.getenv("RADIAL", "0") == "1"
        if radial:
            s = float(np.vdot(z, c) / np.vdot(z, target))
            if not s > 0:
                raise ValueError("nonpositive overlap")
            rhs = s * target - c
        else:
            rhs = target - c
        damp = pa.shift * max(1e-16, float(np.vdot(z, c)))

        def mat(v):
            b = left(v.reshape(z.shape))
            return (b + transpose(b)).ravel() + damp * v

        # SciPy MINRES with symmetric subspace and a fixed Krylov cap
        A = LinearOperator((z.size, z.size), matvec=mat, dtype=float)
        v, info = minres(A, rhs.ravel(), rtol=pa.rtol * 0.05, maxiter=pa.iters)
        size = norm(v)
        trace.append([float(norm(rhs) / norm(target)), float(size)])
        if not np.isfinite(size) or size > 1.5 or size < pa.stop:
            break
        factor = relax
        if radial:
            # Backtrack the projected scale-invariant residual along the Newton step.
            v = v.reshape(z.shape)
            lin = 2 * sym(left(v))
            quad = sym(times(v))
            unit = target / norm(target)
            aim = np.vdot(unit, c)
            oldnorm = norm(c - aim * unit) / aim
            factor = min(factor, 0.04 / size)
            for trial in range(9):
                after = c + factor * (lin + factor * quad)
                newaim = np.vdot(unit, after)
                if newaim > 0 and norm(after - newaim * unit) / newaim < oldnorm:
                    break
                factor *= 0.5
            else:
                factor = 0.0
            trace[-1].extend([s, factor])
        z += factor * v.reshape(z.shape)
        z /= norm(z)
    out = ptrans(back(sym(z)))
    q = lab[lo][0]
    for _ in range(h):
        q = q[..., None] ^ site[0]
    out *= q[..., None] == lab[lo + h][0]
    return out / norm(out), trace


def run(
    n,
    cap,
    label,
    w=2,
    before=1,
    steps=4,
    iters=12,
    shift=0.003,
    p=0.25,
    D=12,
    seed=1.0,
    tol=1.0e-9,
    callback=None,
):
    ti = time.perf_counter()
    y, lab, err = start(n, cap, D)
    pa = Params(cap=cap, steps=steps, iters=iters, shift=shift, stop=0.00005)
    rr = Suffix(n, w, eye_env(), lambda k, e: propagate(e, y[k].transpose(2, 1, 0)))
    E = eye_env()
    a = 0
    lo = 0
    for j in range(n):
        lo = min(max(0, j - before), n - w)
        # Advance left environment only past sites that have left the window
        while a < lo:
            E = propagate(E, y[a])
            a += 1
        hi = lo + w
        old = y[lo]
        for t in y[lo + 1 : hi]:
            old = np.tensordot(old, t, axes=1)
        out, trace = step(old, lab, j, lo, E, rr[hi], pa, p, seed)
        cuts = []
        for i in reversed(range(lo + 1, hi)):
            tags = join(site, lab[i + 1])
            out, r, lab[i], cut = reduce_right(out.reshape(-1, len(tags[0])), tags, cap, tol)
            cuts.append(cut)
            y[i] = r.reshape(len(r), 4, -1)
        t = out.reshape(len(lab[lo][0]), 4, -1)
        y[lo] = t / norm(t)
        # left isometry of outgoing center if next window advances
        if min(max(0, j + 1 - before), n - w) > lo:
            tags = join(lab[lo], site)
            g, u, lab[lo + 1], _ = reduce_right(
                y[lo].reshape(-1, len(lab[lo + 1][0])).T, tags, cap, 1e-13
            )
            y[lo] = u.T.reshape(len(lab[lo][0]), 4, -1)
            y[lo + 1] = np.tensordot(g.T, y[lo + 1], axes=1)
        if callback is not None:
            callback(j, [physical(x) for x in y])
        print(
            json.dumps(
                dict(
                    i=j + 1,
                    n=n,
                    label=label,
                    prep=err,
                    steps=trace,
                    cut=cuts,
                    chi=max(len(b[0]) for b in lab),
                    sec=time.perf_counter() - ti,
                )
            ),
            flush=True,
        )
    z = [physical(a) for a in y]
    save(z, label)
    return z


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], **json.loads(sys.argv[4]))
