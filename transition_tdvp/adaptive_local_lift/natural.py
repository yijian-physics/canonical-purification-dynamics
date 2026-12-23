"""Exact-prefix observers and matched interventions stay outside the controller."""

from hashlib import sha256
from time import perf_counter as tick
import argparse, threading
import numpy as np
from factor_tdvp.tangent_solver import matrix
from ..dynamical_markov import lift_prefix, lift_observe as obs
from ..dynamical_markov.lift_run import save
from ..local_lift_comparison import core
from ..cmi_loss_lift.s120 import reduced, unfold, entropy
from .connected import old, ref, model, DATA, load, watchdog, rss
from .local import Adaptive, Policy


def loss(a, b, n, S, left, w):
    W = set(range(left, left + w))
    F = set(range(n))

    def ent(z, U):
        return entropy(reduced(z, n, sorted(U)))

    offset = ent(a, F - S) - ent(a, W - S)
    i = ent(a, W) + offset - entropy(a)
    o = ent(b, W) + offset - entropy(b)
    return float(i), float(o), float(i - o)


def record(a, b, x, y, n, op, event, g):
    w = event["width"]
    left = event["left"]
    i, o, l = loss(a, b, n, {op.j, op.j + op.width - 1}, left, w)
    f, _w, _, _ = core.geometry(n, op.j, op.width, 4, 6)
    ci, co, l4 = loss(a, b, n, {op.j, op.j + op.width - 1}, f, 4)
    P = unfold(x, n, left, w)
    Q = unfold(y, n, left, w)
    best = lift_prefix.optimum(P, Q)
    if w <= 3:
        val = np.linalg.svd(Q @ P.conj().T, compute_uv=False).sum()
        assert abs(best**2 - 2 + 2 * val) < 1e-10
    q = next(v for v in event["queries"] if v["w"] == w and v["r"] == event["chosen_r"])
    sub = range(q["off"], q["off"] + q["r"])
    gate = core.fit(reduced(a, n, sub), reduced(b, n, sub), left - q["off"], w)
    fresh = np.linalg.norm(gate.act(P[None])[0] - Q)
    actual = np.linalg.norm(g.act(P[None])[0] - Q)
    return dict(
        left=left,
        w=w,
        r=event["r"],
        chosen_r=q["r"],
        incoming=i,
        outgoing=o,
        loss=l,
        common_in=ci,
        common_loss=l4,
        best=best,
        bound=np.sqrt(-2 * np.expm1(-max(0, l) / 2)),
        refit=fresh,
        implemented=actual,
        check=event["check"],
        post=event["post"],
        gap=max(v["gap"] for v in event["queries"]),
        discard=event["displacement"],
    )


def branch(ini, t, h, phase, ops, refin):
    n = ini.n
    saved = sha256(b"".join(x.tobytes() for x in ini.y.tensors)).hexdigest()
    out = []
    variants = [
        ("common", 4, 6, 32, 1),
        ("halo", 4, 7, 32, 1),
        ("width", 5, 6, 32, 1),
        ("cap", 4, 6, 64, 1),
    ]
    if phase == "A":
        variants.append(("half", 4, 6, 32, 2))
    target = ref.root(ref.rho(n, 0.5, t, phase == "B"))
    for kind, w, r, cap, k in variants:
        st = tick()
        run = old.Lift(n, w, r, cap)
        run.y = ini.duplicate().y
        cost = tick() - st
        assert sha256(b"".join(x.tobytes() for x in run.y.tensors)).hexdigest() == saved
        rho = refin
        peak = 0.0
        count = 0
        for op in old.strang(n, 0.5, h / k) * k if k == 2 else ops:
            st = tick()
            run.step(op)
            cost += tick() - st
            count += int(op.kind == "mix")
            rho = obs.exact_op(rho, op)
            peak = max(peak, np.linalg.norm(matrix(run.y) - ref.root(rho)))
        out.append(
            dict(
                t=t,
                h=h,
                phase=phase,
                variant=kind,
                w=w,
                r=r,
                cap=cap,
                substeps=k,
                input=saved,
                cost=cost,
                mixes=count,
                peak=peak,
                endpoint=np.linalg.norm(matrix(run.y) - target),
                split=np.linalg.norm(target - ref.root(rho)),
                discard=run.clock["discard"],
            )
        )
    return out


def main(V):
    n = 7
    integrated = Adaptive(n)
    a = ref.rho(n, V, 0)
    x = a
    rows = []
    trials = []
    saved = load(DATA / "final" / f"7_{V}_new.json.gz")["events"]
    s = 0
    for step, (t, h, flag) in enumerate(old.grid(model.TIMES, 0.05)):
        for phase in ["A", "B"] if flag else ["A"]:
            if phase == "A":
                run = integrated
                ops = old.strang(n, V, h)
                rho, root = a, x
            else:
                run = integrated.duplicate()
                rho = ref.rho(n, V, t)
                root = ref.root(rho)
                ops = old.reconstruct(n, t)
            if V and (t in (0.01, 0.2, model.TC, 1.2) or abs(t - 0.0575) < 1e-12):
                trials += branch(run, t, h, phase, ops, rho)
            for k, op in enumerate(ops):
                before = matrix(run.y) if op.kind == "mix" else None
                st = tick()
                left, w, g, _ = run.step(op)
                time = tick() - st
                post = obs.exact_op(rho, op)
                new = ref.root(post) if op.kind == "mix" else obs.exact_op(root, op)
                event = saved[s]
                s += 1
                if op.kind == "mix":
                    info = record(rho, post, root, new, n, op, run.history[-1], g)
                    connected = np.linalg.norm(matrix(run.y) - new)
                    assert abs(connected - event["error"]) < 1.0e-8
                    pre = np.linalg.norm(
                        g.act(unfold(before, n, left, w)[None])[0] - unfold(new, n, left, w)
                    )
                    rows.append(
                        dict(
                            n=n,
                            V=V,
                            step=step,
                            t=t,
                            phase=phase,
                            k=k,
                            j=op.j,
                            fit_and_apply_s=time,
                            connected=connected,
                            before_cut=pre,
                            **info,
                        )
                    )
                rho, root = post, new
            if phase == "A":
                a, x = rho, root
    assert len(saved) == s and rss() < 2048
    save(DATA / f"natural_{V}.csv.gz", rows)
    if trials:
        save(DATA / "branches.csv", trials)
    for k in ("A", "B"):
        subset = [r for r in rows if r["phase"] == k]
        print(
            V,
            k,
            len(subset),
            max(r["best"] - r["bound"] for r in subset),
            max(r["best"] for r in subset),
            max(r["connected"] for r in subset),
        )


if __name__ == "__main__":
    threading.Thread(target=watchdog, daemon=True).start()
    main(0.5)
    main(0.0)
