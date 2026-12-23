"""Score each physical prefix. No observer variable crosses the numerical interface."""

import gzip, hashlib, json, threading
from dataclasses import replace
from pathlib import Path
from time import perf_counter as now

import numpy as np
from .solver import Context, local, old, norm
from ..cmi_loss_complexity.trajectory.uncut import act, sim as m

HERE = Path(__file__).resolve().parent
OUT = HERE / "spin"
CASES = (
    [(5, 64.0, 0.2, 0.0025)]
    + [(n, v, 0.2, 0.01) for n in [5, 7] for v in (1.3, 3.6)]
    + [(5, v, 0.16, 0.0025) for v in (52.0, 76.0)]
)
ARMS = ["v2", "fit", "correction", "combined"]


def jobs():
    for i, case in enumerate(CASES):
        for arm in ARMS:
            yield i, arm
        if case[0] == 5:
            for arm in ARMS:
                yield i, arm + "-nocut"
        if i in (0, 1, 3):
            for arm in ("single", "short", "nohalo"):
                yield i, arm


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fresh(n, arm):
    p = local.Policy()
    if arm.endswith("-nocut"):
        p = replace(p, cut=0.0)
        arm = arm.split("-")[0]
    if arm == "v2":
        return local.Adaptive(n, policy=p)
    if arm == "nohalo":
        p = replace(p, r=4)
    run = Context(n, mode=arm if arm in ("single", "fit", "correction") else "combined", policy=p)
    if arm == "short":
        run.depth = 1
    return run


def run(i, arm):
    n, v, t, dt = CASES[i]
    obs = now()
    a = x = raw = num = m.ref.rho(n, v, 0.0)
    err = np.zeros_like(raw)
    ss = 0.0
    seq = []
    live = now()
    controller = fresh(n, arm)
    cost = now() - live
    setup = cost
    for time, h, _ in m.lift.grid([t], dt):
        live = now()
        ops = m.lift.strang(n, v, h)
        cost += now() - live
        for k, op in enumerate(ops):
            live = now()
            l, w, g, cut = controller.step(op)
            wall = now() - live
            cost += wall
            meta = controller.history[-1]
            b = m.exact_op(a, op)
            mix = op.kind == "mix"
            z = m.ref.root(b) if mix else m.exact_op(x, op)
            # Separate replay streams. Errors remain signed complex matrices.
            inc = act(x, n, l, w, g) - z
            prior = act(err, n, l, w, g)
            err = prior + inc
            cross = 2.0 * np.vdot(prior, inc).real
            raw = act(raw, n, l, w, g)
            assert norm(raw - z - err) < 1e-9
            ss += norm(inc) ** 2
            pre = act(num, n, l, w, g)
            result = m.matrix(controller.y.tensors)
            row = dict(
                t=time,
                idx=k,
                j=op.j,
                d=op.width,
                arg=op.arg,
                kind=op.kind,
                l=l,
                w=w,
                seconds=wall,
                elapsed=cost,
                defect=meta["defect"],
                rank=meta["rank"],
                cut=cut,
                displacement=meta["displacement"],
                inc=norm(inc),
                cross=cross,
                uncut=norm(raw - z),
                rss_error=np.sqrt(ss),
                replay_diff=norm(raw - z - err),
                before=norm(num - x),
                numerical_pre=norm(pre - z),
                post=norm(result - z),
                gap=norm(result - raw),
                actual_cut=norm(result - pre),
            )
            if mix:
                j = op.j
                cells = {j, j + op.width - 1}
                X, Z = [m.unfold(u, n, l, w) for u in (x, z)]
                ci, co, L = m.loss(a, b, n, cells, l, w)
                l4 = old.start(n, j, op.width, 4)
                q = next(
                    q
                    for q in meta["queries"]
                    if (q["left"], q["w"], q["r"]) == (l, w, meta["chosen_r"])
                )
                o, r = q["off"], q["r"]
                rho = m.reduced(num @ num.conj().T, n, range(o, o + r))
                sig = rho + op.arg * (m.lift.flip(rho, j - o, op.width) - rho)
                orig = old.fit(rho, sig, l - o, w)[0] if arm.split("-")[0] != "v2" else g
                B = orig.basis

                def outside(u):
                    return norm(u - B @ (B.conj().T @ u))

                e = g.act(X[None])[0] - Z
                row.update(
                    ci=ci,
                    co=co,
                    loss=L,
                    loss4=m.loss(a, b, n, cells, l4, 4)[2],
                    best=m.optimum(X, Z),
                    outside=outside(X),
                    missed=outside(Z - X),
                    inside=norm(B.conj().T @ e),
                    external=outside(e),
                    training=orig.residual,
                    check=meta["check"],
                    post_check=meta["post"],
                    queries=meta["queries"],
                    chosen_r=r,
                    r=meta["r"],
                    off=meta["off"],
                    feedback=meta.get("feedback"),
                )
            if k == len(ops) - 1:
                continuous = m.ref.root(m.ref.rho(n, v, time))
                row.update(
                    splitting=norm(z - continuous),
                    continuous=norm(result - continuous),
                    uncut_continuous=norm(raw - continuous),
                )
            seq.append(row)
            a, x, num = b, z, result
            if cost > 180:
                break
        if cost > 180:
            break
    return dict(
        case=i,
        n=n,
        v=v,
        t=t,
        dt=dt,
        arm=arm,
        sequence=seq,
        seconds=cost,
        setup=setup,
        bill=controller.bill(),
        observer_s=now() - obs - cost,
        rss=m.rss(),
        source=sha(Path(__file__)),
        freeze=sha(HERE / "frozen.sha256"),
    )


def data(i, arm):
    return OUT / f"{i}-{arm}.json.gz"


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    OUT.mkdir(exist_ok=True)
    for i, arm in jobs():
        path = data(i, arm)
        if path.exists():
            continue
        result = run(i, arm)
        payload = json.dumps(
            result, separators=(",", ":"), default=lambda a: a.item(), allow_nan=False
        )
        path.write_bytes(gzip.compress(payload.encode(), mtime=0))
        seq = result["sequence"]
        print(
            i,
            arm,
            len(seq),
            max(max(r["post"], r.get("continuous", 0)) for r in seq),
            seq[-1]["uncut"],
            seq[-1]["rss_error"],
            result["seconds"],
            result["rss"],
        )
