"""Physical adapters, timed gate stream and independent split/unsplit observers."""

from dataclasses import asdict, replace
import argparse, hashlib, json, gzip, threading
from pathlib import Path
from time import perf_counter as tick
import numpy as np
from factor_tdvp.tangent_solver import matrix, tn
from ..dynamical_markov import lift as old, reference as ref, model, lift_observe as obs
from ..dynamical_markov.lift_run import rss
from ..adaptive_spatial_siip.accuracy_trials import observe
from ..scaling_adaptive_siip.cross import watchdog
from .solver import Adaptive, Policy, lift_basis, defect

HERE = Path(__file__).parent
DATA = HERE / "data"
SEED = 829617


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(
        data, default=lambda x: x.item(), allow_nan=False, separators=(",", ":")
    ).encode()
    path.write_bytes(gzip.compress(payload, mtime=0))


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def geometry(n):
    rng = np.random.default_rng(SEED)
    axes = [np.diag(np.exp([1j * r / 2, -1j * r / 2])) for r in rng.uniform(-np.pi, np.pi, n)]

    def change(rows):
        return [
            (
                float(c * rng.uniform(0.85, 1.15)),
                {i: axes[i] @ a @ axes[i].conj().T for i, a in ops.items()},
            )
            for c, ops in rows
        ]

    h, l = map(change, model.terms(n, 0.5))
    return axes, h, l


def schedule(n, V, h, rot):
    if rot is None:
        return old.strang(n, V, h)
    _, H, L = rot
    diag = [
        old.Op("z" if len(o) == 1 else "zz", min(o), max(o) - min(o) + 1, h * c / 2)
        for c, o in H[n - 1 :]
    ]
    return (
        diag
        + [old.Op("mix", i, 2, -0.5 * np.expm1(-2 * c * h)) for i, (c, _) in enumerate(L)]
        + [old.Op("xx", i, 2, h * c) for i, (c, _) in enumerate(H[: n - 1])]
        + diag[::-1]
    )


def phases(axes):
    x = np.ones(1, complex)
    for a in axes:
        x = np.kron(x, a.diagonal())
    return x


def rotate(r, u):
    return u[:, None] * r * u.conj()[None, :]


def execute(run, op, rot):
    if rot is None or op.kind in ("z", "zz"):
        return run.step(op)
    # Exact physical-axis change on both members of each paired site.
    j, d = op.j, op.width
    u = phases(rot[0][j : j + d])
    if op.kind == "mix":

        def transform(a, at, width):
            start = j - at
            v = phases(rot[0][start : start + len(a).bit_length() - 1])
            return rotate(oldflip(rotate(a, v.conj()), at, width), v)

        oldflip = old.flip
        if isinstance(run, Adaptive):
            return run.update(j, d, lambda a, k: (1 - op.arg) * a + op.arg * transform(a, j - k, d))
        old.flip = transform
        try:
            return run.step(op)
        finally:
            old.flip = oldflip
    f = np.eye(len(u))[np.arange(len(u)) ^ ((1 << (d - 1)) | 1)]
    v = rotate(f, u)
    if op.kind == "xx":
        v = np.cos(op.arg) * np.eye(len(v)) - 1j * np.sin(op.arg) * v
    if isinstance(run, Adaptive):
        return run.coherent(j, d, v)
    before = old.doubled
    old.doubled = lambda q: lift_basis(v, d)
    try:
        return run.step(op)
    finally:
        old.doubled = before


class Dense:
    def __init__(self, n, V, rot, steps):
        self.n, self.V = n, V
        self.diag = phases(rot[0]) if rot else None
        self.roots = {}
        if rot:
            ts = [t for t, h, flag in steps]
            self.roots = dict(zip(ts, observe(n, *rot[1:], ts)))
        self.a = ref.rho(n, V, 0.0)
        self.ay = self.a.copy()

    def begin(self, t, h, phase):
        self.spin = self.roots[t] if self.diag is not None else ref.root(ref.rho(self.n, self.V, t))
        if phase == "B":
            self.by = self.spin if self.diag is None else rotate(self.spin, self.diag.conj())
            self.b = self.by @ self.by

    def gate(self, y, op, phase):
        a = phase == "A"
        rho = self.a if a else self.b
        root = self.ay if a else self.by
        rho = obs.exact_op(rho, op)
        root = ref.root(rho) if op.kind == "mix" else obs.exact_op(root, op)
        if a:
            self.a, self.ay = rho, root
        else:
            self.b, self.by = rho, root
        target = rotate(root, self.diag) if self.diag is not None else root
        return np.linalg.norm(matrix(y) - target), 0.0

    def end(self, y, t, phase):
        if phase == "A":
            exact = self.spin
            split = self.ay if self.diag is None else rotate(self.ay, self.diag)
        else:
            exact = self.by if self.diag is None else rotate(self.by, self.diag)
            split = exact
            if self.diag is None:
                assert np.linalg.norm(exact - ref.root(ref.rho(self.n, self.V, t, True))) < 1e-6
        return np.linalg.norm(matrix(y) - exact), 0.0, np.linalg.norm(split - exact)


def run(args):
    n, V, arm = args.n, args.v, args.arm
    tag = args.tag or f"{n}_{V}_{arm}"
    out = DATA / args.group / (tag + ".json.gz")
    clocks = [t for t in model.TIMES if t <= args.end]
    if args.dense:
        clocks = sorted(set(clocks + [i / 100 for i in range(9, 21)]))
    steps = list(old.grid(clocks, args.dt))
    rotated = args.rotated
    if rotated:
        assert n == 7 and V == 0.5
    assert not out.exists(), out
    t0 = tick()
    rot = geometry(n) if rotated else None
    policy = Policy()
    if arm == "new":
        run = Adaptive(n)
    elif arm in ("nocheck", "nogap", "strict", "tight"):
        policy = replace(
            policy,
            **{
                "nocheck": {"check": False},
                "nogap": {"compare": False},
                "strict": {"conservative": True},
                "tight": {"cut": 1e-12, "cap": 64},
            }[arm],
        )
        run = Adaptive(n, policy)
    else:
        w, r, c = map(int, arm.split("-"))
        run = old.Lift(n, w, r, c)
    A = tick() - t0
    B = 0.0
    observer = tick()
    if n <= 9:
        scorer = Dense(n, V, rot, steps)
    else:
        from .large import Large

        scorer = Large(n, V)
    assert tn.distance(run.y, tn.vacuum(n)) < 1e-12
    obs_s = tick() - observer
    rows = []
    events = []
    stop = ""
    primary = {5: 180, 7: 360, 9: 1200}
    budget = (primary[n] if V else 120) if n <= 9 else ({33: 120, 65: 90}.get(n, 180) if V else 120)
    if rotated:
        budget = 180
    for idx, (t, h, anchor) in enumerate(steps):
        for phase in (
            ["A", "B"]
            if anchor and (t in model.TIMES) and (n <= 13 or not V or t <= 0.01)
            else ["A"]
        ):
            ts = tick()
            if phase == "A":
                state = run
                ops = schedule(n, V, h, rot)
            else:
                state = run.duplicate()
                ops = old.reconstruct(n, t)
            spent = tick() - ts
            ts = tick()
            scorer.begin(t, h, phase)
            obs_s += tick() - ts
            peak = 0.0
            for k, op in enumerate(ops):
                ts = tick()
                left, width, g, cut = execute(state, op, rot)
                if isinstance(state, Adaptive):
                    meta = state.history[-1]
                else:
                    meta = {
                        "left": left,
                        "width": width,
                        "cut": cut,
                        "gate_rank": len(g.rotation) if op.kind == "mix" else 0,
                        "defect": state.clock["max_unitary_defect"],
                        "r": r if op.kind == "mix" else 0,
                    }
                spent += tick() - ts
                ts = tick()
                e, delta = scorer.gate(state.y, op, phase)
                upper = e + delta + 2e-6
                peak = max(peak, upper)
                events.append(
                    dict(
                        t=t,
                        idx=idx,
                        k=k,
                        phase=phase,
                        op=asdict(op),
                        error=e,
                        radius=delta,
                        upper=upper,
                        elapsed=spent,
                        meta=meta,
                    )
                )
                obs_s += tick() - ts
                if n > 9 and V and phase == "B":
                    over = spent > 60
                elif n > 9 and V:
                    over = A + spent > budget
                else:
                    over = A + B + spent > budget
                if over:
                    stop = "budget"
                    break
            if phase == "A":
                A += spent
            else:
                B += spent
            ts = tick()
            if k + 1 == len(ops):
                e, delta, split = scorer.end(state.y, t, phase)
                obs_s += tick() - ts
                upper = e + delta + 2e-6
                rows.append(
                    dict(
                        phase=phase,
                        t=t,
                        idx=idx,
                        h=h,
                        anchor=anchor,
                        error=e,
                        radius=delta,
                        upper=upper,
                        peak=max(peak, upper),
                        split=split,
                        A=A,
                        B=spent if phase == "B" else 0.0,
                        standalone=A + (spent if phase == "B" else 0.0),
                        total=A + B,
                        rss=rss(),
                        observer=obs_s,
                        drift=abs(tn.norm(state.y) - 1),
                        bill=state.bill(),
                    )
                )
            if stop:
                break
        if stop:
            break
        if anchor:
            print(tag, t, round(A + B, 3), round(obs_s, 3), round(peak, 7), flush=True)
    save(
        out,
        dict(
            params=vars(args),
            policy=asdict(policy) if isinstance(run, Adaptive) else None,
            manifest=digest(HERE / "frozen.sha256"),
            driver=digest(__file__),
            budget=budget,
            rows=rows,
            events=events,
            stop=stop,
            A=A,
            B=B,
            rss=rss(),
            observer=obs_s,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int)
    p.add_argument("v", type=float)
    p.add_argument("arm")
    p.add_argument("--group", default="grid")
    p.add_argument("--tag")
    p.add_argument("--rotated", action="store_true")
    p.add_argument("--dense", action="store_true")
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--end", type=float, default=1.2)
    threading.Thread(target=watchdog, daemon=True).start()
    run(p.parse_args())
