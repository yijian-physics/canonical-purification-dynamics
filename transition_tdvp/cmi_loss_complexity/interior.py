"""Isolated fixed physical XX probes. The solver interface sees only a common MPO."""

from dataclasses import asdict, replace
from pathlib import Path
import argparse, gzip, hashlib, json, threading
from time import perf_counter as now
import numpy as np
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from ..adaptive_local_lift import local, solver
from ..compact_siip import ranked
from ..compact_siip.adaptive import tt
from ..adaptive_local_lift.natural import loss, unfold, reduced, core
from ..dynamical_markov import reference as ref
from ..dynamical_markov.lift import Op, flip
from ..dynamical_markov.lift_prefix import optimum
from ..scaling_adaptive_siip.cross import watchdog
from ..adaptive_spatial_siip.crossing import rss

HERE = Path(__file__).resolve().parent
OUT = HERE / "raw"
VSET = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
TIMES = (0.2, 0.5, 1.0, 2.0)
EARLY = (0.001, 0.01)
PROBS = (0.0, 0.05, 0.15, 0.30, 0.40, 0.45, 0.49, 0.50)
END = 0.125
Q = -np.expm1(-2 * END) / 2
GUARD = 2e-6
PIN = "65816360f348793b0156eade7306a04618a1b2dd"


def sha(x):
    return hashlib.sha256(x).hexdigest()


def verify():
    for line in (HERE / "frozen.sha256").read_text().splitlines():
        h, path = line.split()
        if sha((HERE.parents[1] / path).read_bytes()) != h:
            raise ValueError(path)
    for mod, name in [
        (local, "adaptive_local_lift/policy2"),
        (ranked, "rank_controlled_siip/policy"),
    ]:
        assert Path(mod.__file__).resolve().parent.parent == HERE.parent
        assert json.loads((HERE.parent / (name + ".json")).read_text()) == asdict(mod.Policy())
    return sha((HERE / "frozen.sha256").read_bytes())


def cases(n, all_nine=False):
    for v in VSET:
        for t in TIMES + EARLY:
            if n < 9 or all_nine:
                ps = PROBS
            elif t in EARLY:
                ps = (0.0,)
            else:
                ps = (0.0, 0.5) + ((0.15,) if t in (0.5, 1.0) else ())
            for p in ps:
                yield v, t, p, "main" if t in TIMES else "early"
            if n < 9:
                yield v, t, float(-np.expm1(-t)), "schedule"
    if n < 9:
        for v in [32.0, 64.0]:
            for p in [0.0, 0.5]:
                yield v, 1 / v, p, "short"
        for v in [0.5, 2.0, 4.0]:
            for t in [4.0, 8.0]:
                for p in [0.0, 0.5]:
                    yield v, t, p, "late"


def label(n, v, t, p, kind):
    return f"{kind}_{n}_{v}_{t}_{p}"


def stats(x, n):
    norm = np.linalg.norm(x)
    a = tn.to_interleaved(x, n).reshape(1, -1) / max(1e-20, norm)
    ranks = []
    ents = []
    tail8 = []
    for i in range(1, n):
        s = np.linalg.svd(a.reshape(4**i, -1), compute_uv=False)
        p = s * s
        ranks.append(int((np.cumsum(p[::-1]) > 1e-4).sum()))
        ents.append(-p @ np.log(np.maximum(p, 1e-300)))
        tail8.append(np.linalg.norm(s[8:]))
    return dict(norm=norm, rank=max(ranks), ranks=ranks, entropy=max(ents), tail8=max(tail8))


def differential(a, da, n):
    ind = np.where(np.any(a != 0, axis=0))[0]
    ix = np.ix_(ind, ind)
    e, u = np.linalg.eigh(a[ix])
    y = np.sqrt(np.maximum(e, 0))
    k = y[:, None] + y[None, :]
    src = u.conj().T @ da[ix] @ u
    keep = k > 1e-7 * y.max()
    z = np.zeros_like(a)
    z[ix] = u @ np.divide(src, k, out=np.zeros_like(src), where=keep) @ u.conj().T
    res = np.linalg.norm(src[~keep]) / max(np.linalg.norm(da), 1e-20)
    return dict(**stats(z, n), supported_ratio=k.max() / k[keep].min(), omitted=res)


def ritz(y, j):
    # Replay only the first trial-space construction in a separate observer.
    runner = ranked.Runner(ranked.Policy(), None)
    runner.engine = "midpoint"
    runner.tiles = True
    b = list(y)
    for i in (j, j + 1):
        b[i] = np.kron(ref.X, ref.X) @ b[i]
    x = runner.mix(tt(y), (runner.p.seed * np.sqrt(Q), tt(b)))
    z = ranked.old.make_space(x)
    A = ranked.scaling.Tiled(z, x)
    v = np.random.default_rng(120097).normal(size=z.dimension)
    basis = []
    images = []
    for _ in range(12):
        if np.linalg.norm(v) < 1e-13:
            break
        q = v / np.linalg.norm(v)
        basis.append(q)
        v = A(q)
        images.append(v.copy())
        for __ in range(2):
            for vec in basis:
                v -= vec * (vec @ v)
    a = np.array(basis) @ np.array(images).T
    assert np.linalg.norm(a - a.T) < 1e-7
    eig = np.linalg.eigvalsh(a)
    return dict(dim=z.dimension, ritz=eig, ratio=eig.max() / min(eig[eig > 1e-7 * eig.max()]))


def run_ranked(y, j, seconds):
    tick = now()
    path, s = ranked.expose(
        [z.copy() for z in y],
        {j: ref.X, j + 1: ref.X},
        END,
        policy=ranked.Policy(),
        seconds=seconds,
    )
    cost = now() - tick
    logs = s.get("details", [])
    return path, dict(
        seconds=cost,
        rss=rss(),
        methods=sorted({q["method"] for q in logs}),
        velocity_bond=max([q.get("work", 0) for q in logs] + [0]),
        per_call=s.get("action_s", 0) / max(1, s.get("matvecs", 0)),
        residuals=[q.get("rel", q.get("relative_residual")) for q in logs],
        **{
            k: s.get(k, 0)
            for k in "backend status forces max_dim max_rank work_rank max_res compression setup_s source_s solve_s opening_s retract_s retries rank_retries matvecs iterations action_s scratch_bytes tile_cache real_cache history_bytes strict_retries".split()
        },
    )


def run_gate(y, j, control=None):
    tick = now()
    po = (
        local.Policy()
        if control is None
        else replace(local.Policy(), w=control[0], r=control[1], cap=control[2], fixed=True)
    )
    model = local.Adaptive(len(y), policy=po, y=y)
    l, w, g, cut = model.step(Op("mix", j, 2, Q))
    cost = now() - tick
    return (
        model.y,
        g,
        dict(model.history[-1], seconds=cost, rss=rss(), cap=po.cap, bill=model.bill()),
    )


def controls(n, t, p):
    yield "adaptive", None
    yield "fixed", (4, min(6, n - 1), 32)
    if n >= 7:
        yield "wide", (6, min(8, n - 1), 32)
    if t in (0.2, 0.5) and p in (0.0, 0.5):
        yield "tight", (4, min(6, n - 1), 64)
        yield "cheap", (3, 4, 8)
        yield "thin", (4, min(5, n - 1), 32)


def geometry(a, b, x, z, n, j, left, w):
    ci, co, L = loss(a, b, n, {j, j + 1}, left, w)
    d = optimum(unfold(x, n, left, w), unfold(z, n, left, w))
    return dict(ci=ci, co=co, L=L, d=d, left=left, w=w)


def trial(n, v, t, p, kind, identity, reverse=False):
    start = now()
    j = n // 2 - 1
    a = ref.bath_layer(ref.rho(n, v, t), p)
    x = ref.root(a)
    y = matrix_to_mpo(x, n)
    prep = now() - start
    digest = lambda: sha(b"".join(c.tobytes() for c in y.tensors))
    h = digest()
    inp = np.linalg.norm(matrix(y) - x)
    assert inp < 1e-10
    budget = 16 if kind == "retry" else (4 if n < 9 else 8)
    out = {}
    for name, c in ([("ranked", None)] + list(controls(n, t, p)))[:: (-1 if reverse else 1)]:
        if name == "ranked":
            path, s = run_ranked(y.tensors, j, budget)
        else:
            out[name] = run_gate(y.tensors, j, c)
        assert digest() == h
    stamp = now()
    da = flip(a, j, 2) - a
    b = a + Q * da
    z = ref.root(b)
    events = []
    for u, state in path:
        target = z if u == END else x if u == 0 else ref.root(a - 0.5 * np.expm1(-2 * u) * da)
        events.append([u, np.linalg.norm(matrix(tt(state)) - target)])
    s["trace"] = events
    s["peak"] = max([inp] + [row[1] for row in events])
    s["complete"] = bool(
        events and events[-1][0] == END and s["status"] == "complete" and s["seconds"] <= budget
    )
    windows = {}

    def observe(left, w):
        if str(w) not in windows:
            windows[str(w)] = geometry(a, b, x, z, n, j, left, w)
        assert windows[str(w)]["left"] == left

    for w in [4, 6] if n > 5 else [4]:
        observe(solver.start(n, j, 2, w), w)
    gates = {}
    for key, (result, g, meta) in out.items():
        l, w = meta["left"], meta["width"]
        observe(l, w)
        P, Z = unfold(x, n, l, w), unfold(z, n, l, w)
        q = next(
            r
            for r in meta["queries"]
            if r["left"] == l and r["w"] == w and r["r"] == meta["chosen_r"]
        )
        interval = range(q["off"], q["off"] + q["r"])
        fresh = core.fit(reduced(a, n, interval), reduced(b, n, interval), l - q["off"], w)
        pre = np.linalg.norm(g.act(P[None])[0] - Z)
        post = np.linalg.norm(matrix(result) - z)
        meta["post_check"] = meta.pop("post")
        gates[key] = dict(
            **meta,
            refit=np.linalg.norm(fresh.act(P[None])[0] - Z),
            pre=pre,
            post=post,
            peak=max(inp, post),
            complete=meta["seconds"] <= budget,
        )
    diag = ritz(y.tensors, j) if n <= 7 else None
    return dict(
        n=n,
        v=v,
        t=t,
        p=p,
        kind=kind,
        j=j,
        identity=identity,
        digest=h,
        input_error=inp,
        bond=y.bond_dimension(),
        prep=prep,
        budget=budget,
        overlap=np.vdot(x, flip(x, j, 2)).real,
        root=stats(x, n),
        output=stats(z, n),
        update=stats(z - x, n),
        velocity=differential(a, da, n),
        projected=diag,
        windows=windows,
        gates=gates,
        ranked=s,
        observer=now() - stamp,
        rss=rss(),
    )


def serialize(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(
        gzip.compress(
            json.dumps(obj, default=serialize, allow_nan=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
    tmp.replace(p)


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    arg = parser.parse_args()
    threading.Thread(target=watchdog, daemon=True).start()
    identity = verify()
    for i, row in enumerate(cases(arg.n, arg.full)):
        path = arg.out / (label(arg.n, *row) + ".json.gz")
        if i % arg.parts != arg.shard or path.exists():
            continue
        result = trial(arg.n, *row, identity, i % 2)
        write(path, result)
        r = result["ranked"]
        print(
            i,
            row,
            r["status"],
            r["seconds"],
            r["peak"],
            result["windows"]["4"]["L"],
            rss(),
            flush=True,
        )
