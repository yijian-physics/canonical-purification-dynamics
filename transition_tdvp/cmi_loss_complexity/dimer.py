"""Independent large open-chain observer for V=0. Export paired physical cores."""

from .interior import (
    np,
    ref,
    tn,
    tt,
    solver,
    core,
    flip,
    reduced,
    END,
    Q,
    watchdog,
    rss,
    now,
    verify,
    threading,
    OUT,
    write,
    run_gate,
    run_ranked,
    controls,
    sha,
    label,
    TIMES,
)
from ..dynamical_markov.spatial_reference import _copy, chain_distance
from ..dynamical_markov.lift_prefix import optimum


def inputs(t, p, j):
    d = ref.dimer(t)
    a = (1 - p) * d + p * (ref.F @ d @ ref.F)
    u = np.kron(ref.X, np.eye(2)) if j % 2 == 0 else np.kron(np.eye(2), ref.X)
    return a, u


def embed(n, j, x, z):
    cores = [_copy] * n
    cores[0] = _copy[:1]
    cores[-1] = _copy[:, :, :1]
    for site in range(1, n, 2):
        b = z if site == 2 * (j // 2) + 1 else x
        cores[site] = _copy * b.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)[:, None, :]
    return cores


def pair(y, l, w):
    # QR only the exterior, separately from each end. Both inputs have the
    # same exterior cores, so this fixes the same left and right bases.
    x = tt(y)
    x.center = 0
    x.move_center(l)
    x.center = len(y) - 1
    x.move_center(l + w - 1)
    return solver.block(x, l, w)


def offset(a, j):
    # Tracing j,j+1 removes edge j and equates the two adjacent XORs
    # on bra and ket. Untouched dimers' entropies cancel against S(rho).
    jj = 1 if j % 2 else 2
    d = ref._embed(a, 2)
    return ref.entropy(reduced(d, 5, sorted(set(range(5)) - {jj, jj + 1}))) - 2 * ref.entropy(a)


def geom(y, z, info, l, w):
    a, dS = info
    X, Z = pair(y, l, w), pair(z, l, w)
    rho = solver.marginal(X, w)
    sig = solver.marginal(Z, w)
    j = a[0]
    keep = sorted(set(range(w)) - {j - l, j - l + 1})
    ci = a[1] + ref.entropy(rho) - ref.entropy(reduced(rho, w, keep))
    L = dS - ref.entropy(sig) + ref.entropy(rho)
    rows = lambda u: u.transpose(1, 0, 2).reshape(4**w, -1)
    return dict(ci=ci, co=ci - L, L=L, left=l, w=w, d=optimum(rows(X), rows(Z)))


def metric(cores):
    y = tt(cores)
    y.move_center(0)
    norm = np.linalg.norm(y.tensors[0])
    ranks = []
    ents = []
    tail = []
    for i in range(y.n - 1):
        y.move_center(i)
        s = np.linalg.svd(y.tensors[i].reshape(-1, y.tensors[i].shape[-1]), compute_uv=False) / norm
        ranks.append(int((np.cumsum(s[::-1] ** 2) > 1e-4).sum()))
        ents.append(-(s**2) @ np.log(np.maximum(s**2, 1e-300)))
        tail.append(np.linalg.norm(s[8:]))
    return dict(norm=norm, rank=max(ranks), ranks=ranks, entropy=max(ents), tail8=max(tail))


def trial(n, t, p, identity, reverse=False):
    start = now()
    j = n // 2 - 1
    a, u = inputs(t, p, j)
    x = ref.root(a)
    raw = embed(n, j, x, x)
    y, cut = tn.compress(tt(raw), 4, tolerance=1e-14)
    prep = now() - start
    digest = lambda: sha(b"".join(r.tobytes() for r in y.tensors))
    h = digest()
    inp = chain_distance(raw, y.tensors)
    assert inp < 1e-11
    budget = 8
    out = {}
    for arm, c in ([("ranked", None)] + list(controls(n, t, p)))[:: (-1 if reverse else 1)]:
        if arm == "ranked":
            path, s = run_ranked(y.tensors, j, budget)
        else:
            out[arm] = run_gate(y.tensors, j, c)
        assert digest() == h
    stamp = now()
    da = u @ a @ u - a
    b = a + Q * da
    z = ref.root(b)
    target = embed(n, j, x, z)
    info = ((j, offset(a, j)), ref.entropy(b) - ref.entropy(a))
    trace = []
    for exposure, state in path:
        tar = embed(n, j, x, ref.root(a - 0.5 * np.expm1(-2 * exposure) * da))
        trace.append([exposure, chain_distance(state, tar)])
    s.update(
        trace=trace,
        peak=max([inp] + [q[1] for q in trace]),
        complete=bool(
            trace and trace[-1][0] == END and s["status"] == "complete" and s["seconds"] <= budget
        ),
    )
    windows = {str(w): geom(raw, target, info, solver.start(n, j, 2, w), w) for w in (4, 6)}
    gates = {}
    for key, (result, g, meta) in out.items():
        l, w = meta["left"], meta["width"]
        if str(w) not in windows:
            windows[str(w)] = geom(raw, target, info, l, w)
        P, Z = pair(raw, l, w), pair(target, l, w)
        q = next(
            r
            for r in meta["queries"]
            if r["left"] == l and r["w"] == w and r["r"] == meta["chosen_r"]
        )
        r, f = q["r"], q["off"]
        m = solver.marginal(pair(raw, f, r), r)
        fresh = core.fit(m, (1 - Q) * m + Q * flip(m, j - f, 2), l - f, w)
        post = chain_distance(result.tensors, target)
        meta["post_check"] = meta.pop("post")
        gates[key] = dict(
            **meta,
            refit=np.linalg.norm(fresh.act(P) - Z),
            pre=np.linalg.norm(g.act(P) - Z),
            post=post,
            peak=max(inp, post),
            complete=meta["seconds"] <= budget,
        )
    e, U = np.linalg.eigh(x)
    v = U @ ((U.conj().T @ da @ U) / (e[:, None] + e[None, :])) @ U.conj().T
    return dict(
        n=n,
        v=0.0,
        t=t,
        p=p,
        kind="main",
        j=j,
        identity=identity,
        digest=h,
        input_error=inp,
        bond=y.bond_dimension(),
        prep=prep,
        budget=budget,
        overlap=np.vdot(x, u @ x @ u).real,
        root=metric(raw),
        output=metric(target),
        update=metric(embed(n, j, x, z - x)),
        velocity=metric(embed(n, j, x, v)),
        projected=None,
        windows=windows,
        gates=gates,
        ranked=s,
        observer=now() - stamp,
        rss=rss(),
    )


if __name__ == "__main__":
    threading.Thread(target=watchdog, daemon=True).start()
    identity = verify()
    for n in [11, 13, 17, 25]:
        for t in TIMES:
            for p in (0.0, 0.5):
                f = OUT / (label(n, 0.0, t, p, "main") + ".json.gz")
                if f.exists():
                    continue
                x = trial(n, t, p, identity, bool(p))
                write(f, x)
                print(
                    n,
                    t,
                    p,
                    x["windows"]["4"],
                    x["ranked"]["backend"],
                    x["ranked"]["peak"],
                    x["rss"],
                )
