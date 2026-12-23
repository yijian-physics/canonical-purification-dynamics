"""Independent physical eleven-site roots via a bounded exchange-sector Taylor sum."""

from .interior import (
    np,
    tn,
    tt,
    ref,
    matrix,
    now,
    solver,
    flip,
    unfold,
    reduced,
    core,
    END,
    Q,
    verify,
    label,
    OUT,
    watchdog,
    threading,
    write,
    sha,
    rss,
    run_ranked,
    run_gate,
    controls,
    optimum as optimal,
)
from ..rank_controlled_siip.reference import basis
from functools import lru_cache


@lru_cache(2)
def density(m, v, t):
    norm = t * (m * np.linalg.norm(basis._local(), 2) + 2 * abs(v) * (m - 1))
    slices = max(1, int(np.ceil(norm / 2)))
    k, err = 0, norm / slices
    while err * slices > 1e-16:
        k += 1
        err *= norm / slices / (k + 1)
    op = basis._step(m, v)
    a = np.array(1.0, complex)
    for _ in range(m):
        a = np.multiply.outer(a, basis._VAC)
    for _ in range(slices):
        b = a
        for r in range(k, 0, -1):
            b = a + (t / slices / r) * op(b)
        a = b
    gap = np.linalg.norm(basis.density(m, t, v) - a)
    assert abs(basis.trace(a) - 1) < 1e-11 and gap < 1e-11
    return a, dict(slices=slices, order=k, tail=err * slices * np.exp(err * slices), cheb=gap)


def expand(a):
    m = a.ndim
    for i in range(m):
        a = (basis._inverse @ a.reshape(16**i, 10, -1)).reshape(16 ** (i + 1), -1)
    return tn.to_matrix(a.ravel(), 2 * m)


def embed(x):
    a = np.zeros((2 * len(x),) * 2, complex)
    ind = np.arange(len(x))
    ind ^= ind << 1
    a[np.ix_(ind, ind)] = x
    return a


def spectral(a):
    e, u = np.linalg.eigh((a + a.conj().T) / 2)
    neg = -np.minimum(e, 0).sum()
    assert neg < 1e-11 and np.linalg.norm(a - a.conj().T) < 1e-11
    y = np.sqrt(np.maximum(e, 0))
    ent = -e @ np.log(np.maximum(e, 1e-300))
    return (u * y) @ u.conj().T, ent, neg, u, y


def words(k):
    i = np.arange(4**k)
    c = i * 0
    for j in range(k):
        c ^= (i >> (2 * j)) & 3
    return c


def sector_blocks(x, row, col):
    a, b = words(row), words(col)
    for s in range(4):
        yield x[np.ix_(a == s, b == s)]


def observe(x, z, a, n, j, w, inc, shift):
    l = solver.start(n, j, 2, w)
    parts = lambda X: sector_blocks(unfold(X, n, l, w), w, n - w)
    sq = 0.0
    for u, v in zip(parts(x), parts(z)):
        if u.shape[0] > u.shape[1]:
            sq += optimal(u, v) ** 2
        else:
            f, _, g = np.linalg.svd(v @ u.conj().T)
            sq += np.linalg.norm(f @ g @ u - v) ** 2
    m = reduced(a, n, range(l, l + w))
    h = ref.entropy(m)
    ci = inc + h - ref.entropy(reduced(m, w, sorted(set(range(w)) - {j - l, j - l + 1})))
    L = shift + h - ref.entropy((1 - Q) * m + Q * flip(m, j - l, 2))
    return dict(ci=ci, co=ci - L, L=L, left=l, w=w, d=np.sqrt(sq))


def stats(x, n):
    z = tn.to_interleaved(x, n)
    norm = np.linalg.norm(z)
    ranks = []
    ent = []
    tail = []
    for j in range(1, n):
        vals = []
        for b in sector_blocks(z.reshape(4**j, -1), j, n - j):
            if b.shape[0] > b.shape[1]:
                b = b.T
            vals.extend(np.maximum(0, np.linalg.eigvalsh(b @ b.conj().T)))
        assert abs(sum(vals) - norm**2) < 1e-9
        p = np.sort(vals) / norm**2
        ranks.append(int((np.cumsum(p) > 1e-4).sum()))
        ent.append(-p @ np.log(np.maximum(p, 1e-300)))
        tail.append(np.sqrt(p[:-8].sum()))
    return dict(norm=norm, rank=max(ranks), ranks=ranks, entropy=max(ent), tail8=max(tail))


def trial(v, t, p, index):
    start = now()
    n, m, j = 11, 5, 4
    raw, inf = density(m, v, t)
    c = basis.bath(raw, np.full(m, p))
    a = expand(c)
    xe, entropy, neg, u, values = spectral(a)
    x = embed(xe)
    y, _ = tn.compress(tt(basis.to_physical(basis.principal(c), tol=1e-10)), 80, tolerance=1e-10)
    prep = now() - start
    gap = np.linalg.norm(matrix(y) - x)
    if gap >= 0.001:
        inf = dict(inf, initial_export=gap)
        y, _ = tn.compress(
            tt(basis.to_physical(basis.principal(c), tol=1e-10)), 160, tolerance=1e-10
        )
        prep = now() - start
        gap = np.linalg.norm(matrix(y) - x)
    assert gap < 0.001
    h = lambda: sha(b"".join(c.tobytes() for c in y.tensors))
    digest = h()
    out = {}
    budget = 8
    for key, policy in ([("ranked", None)] + list(controls(n, t, p)))[:: (-1 if index % 2 else 1)]:
        if key == "ranked":
            path, s = run_ranked(y.tensors, j, budget)
        else:
            out[key] = run_gate(y.tensors, j, policy)
        assert h() == digest
    stamp = now()
    ix = np.arange(len(a)) ^ (1 << (n - j - 2))
    da = a[np.ix_(ix, ix)] - a
    ze, hz, negz, _, _ = spectral(a + Q * da)
    z = embed(ze)
    assert all(tau in (0, END) for tau, _ in path)
    s["trace"] = [
        [u0, np.linalg.norm(matrix(tt(state)) - (x if u0 == 0 else z))] for u0, state in path
    ]
    s["peak"] = max([gap] + [r[1] for r in s["trace"]])
    s["complete"] = bool(
        path and path[-1][0] == END and s["status"] == "complete" and s["seconds"] <= budget
    )
    rho = embed(a)
    inc = ref.entropy(reduced(rho, n, sorted(set(range(n)) - {j, j + 1}))) - entropy
    windows = {
        str(w): observe(x, z, rho, n, j, w, inc, hz - entropy)
        for w in {4, 6} | {g[2]["width"] for g in out.values()}
    }
    gates = {}
    for key, (result, g, meta) in out.items():
        l, w = meta["left"], meta["width"]
        P, Z = unfold(x, n, l, w), unfold(z, n, l, w)
        q = next(
            r
            for r in meta["queries"]
            if r["left"] == l and r["w"] == w and r["r"] == meta["chosen_r"]
        )
        r, f = q["r"], q["off"]
        d = reduced(rho, n, range(f, f + r))
        fresh = core.fit(d, (1 - Q) * d + Q * flip(d, j - f, 2), l - f, w)
        post = np.linalg.norm(matrix(result) - z)
        meta["post_check"] = meta.pop("post")
        gates[key] = dict(
            **meta,
            refit=np.linalg.norm(fresh.act(P[None])[0] - Z),
            pre=np.linalg.norm(g.act(P[None])[0] - Z),
            post=post,
            peak=max(gap, post),
            complete=meta["seconds"] <= budget,
        )
    k = values[:, None] + values[None, :]
    src = u.conj().T @ da @ u
    vel = u @ np.divide(src, k, out=np.zeros_like(src), where=k > 1e-7 * k.max()) @ u.conj().T
    delta = np.sqrt(2**m * inf["tail"] + max(neg, negz))
    return dict(
        n=n,
        v=v,
        t=t,
        p=p,
        kind="extra",
        j=j,
        identity=verify(),
        digest=digest,
        input_error=gap,
        bond=y.bond_dimension(),
        prep=prep,
        budget=budget,
        overlap=np.vdot(xe, xe[np.ix_(ix, ix)]).real,
        root=stats(x, n),
        output=stats(z, n),
        update=stats(z - x, n),
        velocity=stats(embed(vel), n),
        projected=None,
        windows=windows,
        gates=gates,
        ranked=s,
        delta=delta,
        info=inf,
        observer=now() - stamp,
        rss=rss(),
    )


if __name__ == "__main__":
    threading.Thread(target=watchdog, daemon=True).start()
    for v in [0.5, 4.0]:
        for t in [0.2, 0.5]:
            for p in [0.5, 0.0]:
                path = OUT / (label(11, v, t, p, "extra") + ".json.gz")
                if not path.exists():
                    x = trial(v, t, p, int(2 * p))
                    write(path, x)
                    print(v, t, p, x["input_error"], x["ranked"]["status"], x["rss"], flush=True)
