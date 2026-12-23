"""Independent spin observer. Replay accepted gates without any split as a drift control."""

from pathlib import Path
import gzip, hashlib, json, sys, threading
from time import perf_counter as now
import numpy as np
from ..context_corrected_lift.drift import act, m
from .solver import Lift, Adaptive, old, norm
from .response import tangent, metric
from .replicate import save
from ..adaptive_support_bond_lift import solver as original
from unittest.mock import patch
from contextlib import nullcontext

HERE = Path(__file__).resolve().parent
CASES = [(5, 64.0, 0.2, 0.0025)] + [
    (7, v, t, h) for v, t in ((4.0, 2.0), (1.15, 0.63), (2.7, 1.1)) for h in (0.05, 0.025, 0.0125)
]


CASES += [
    (7, v, t, 0.025)
    for v, t in [(0.85, 0.57), (1.4, 0.72), (1.95, 0.83), (2.32, 0.93), (3.12, 1.04), (3.7, 1.25)]
]
CASES += [(7, 0.45, 0.25, 0.0025), (7, 1.4, 0.25, 0.0025)]
ARMS = ["adaptive", "predict", "drift", "joint"]


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def mesh(i):
    n, v, t, h = CASES[i]
    times = [t] + ([a for a in (0.001, 0.01, 0.2, 0.5, 1.0) if a < t] if n == 7 else [])
    return m.lift.grid(times, h)


def direction(ctl, live, z, l, w, arm):
    # Diagnose the actual saved estimate in the accepted gauge. A physical
    # filter is reconstructed for the published discrepancy as a control.
    if not ctl.mem:
        return {}
    cores = ctl.y.tensors.copy()
    store = ctl.mem[-1][2]
    if store is None:
        return {}
    if isinstance(store, tuple):
        cut, F = store
        cores[cut - 1] = cores[cut - 1] @ F
        direction = m.matrix(cores)
    else:
        block = old.block(ctl.y, l, w)
        shift = tangent(block, w, metric(old.marginal(block, w), store))
        u = shift.reshape(shift.shape[0] * 4, -1)
        for j in range(l, l + w - 1):
            q, r = np.linalg.qr(u, mode="reduced")
            cores[j] = q.reshape(-1, 4, len(r))
            u = r.reshape(4 * len(r), -1)
        cores[l + w - 1] = r.reshape(len(r), 4, -1)
        direction = m.matrix(cores)
    d = z - live
    dot = np.vdot(direction, d).real
    size = norm(direction)
    # Remove the radial component, which no unitary can correct to first order.
    radial = np.vdot(live, direction).real
    vec = direction - radial * live
    nv = norm(vec)
    return dict(
        estimate=size,
        dot=dot,
        cos=dot / (size * norm(d)) if size * norm(d) > 1e-16 else None,
        transverse=nv,
        tcos=np.vdot(vec, d).real / (nv * norm(d)) if nv * norm(d) > 1e-16 else None,
    )


def run(i, arm, geometry="auto"):
    n, v, t, h = CASES[i]
    start = now()
    rho = x = live = uncut = m.ref.rho(n, v, 0.0)
    seq = []
    error = np.zeros_like(x)
    stamp = now()
    fixed = "66" if geometry == "fixed" else None
    ctl = (
        Adaptive(n)
        if arm == "adaptive" and not fixed
        else Lift(n, arm="baseline" if arm == "adaptive" else arm, geometry=fixed)
    )
    cost = setup = now() - stamp
    for time, delta, anchor in mesh(i):
        stamp = now()
        ops = m.lift.strang(n, v, delta)
        cost += now() - stamp
        for k, op in enumerate(ops):
            stamp = now()
            l, w, g, cut = ctl.step(op)
            seconds = now() - stamp
            cost += seconds
            q = ctl.history[-1]
            mix = op.kind == "mix"
            b = m.exact_op(rho, op)
            z = m.ref.root(b) if mix else m.exact_op(x, op)
            inc = act(x, n, l, w, g) - z
            carried = act(error, n, l, w, g)
            error = carried + inc
            uncut = act(uncut, n, l, w, g)
            pre = act(live, n, l, w, g)
            live = m.matrix(ctl.y.tensors)
            row = dict(
                time=time,
                idx=k,
                recursion=norm(uncut - z - error),
                transported=norm(error),
                arg=op.arg,
                seconds=seconds,
                elapsed=cost,
                inc=norm(inc),
                cross=2 * np.vdot(carried, inc).real,
                uncut=norm(uncut - z),
                pre=norm(pre - z),
                post=norm(live - z),
                actual_cut=norm(live - pre),
                gap=norm(live - uncut),
                norm_drift=abs(norm(live) - 1),
                new_bond=max([1] + [a.shape[-1] for a in ctl.y.tensors[l : l + w - 1]]),
                **{key if key != "post" else "post_check": val for key, val in q.items()},
            )
            row.update(kind=op.kind, j=op.j, d=op.width)
            if mix:
                cells = {op.j, op.j + op.width - 1}
                geo = {}
                for width in sorted({4, w} | {p["w"] for p in q["queries"]}):
                    left = old.start(n, op.j, op.width, width)
                    ci, co, L = m.loss(rho, b, n, cells, left, width)
                    best = m.optimum(*[m.unfold(r, n, left, width) for r in (x, z)])
                    geo[str(width)] = [ci, co, L, best]
                row["geo"] = geo
                row.update(direction(ctl, live, z, l, w, arm))
            if k == len(ops) - 1:
                target = m.ref.root(m.ref.rho(n, v, time))
                row.update(
                    continuous=norm(live - target),
                    splitting=norm(z - target),
                    uncut_cont=norm(uncut - target),
                )
            rho, x = b, z
            seq.append(row)
            if cost > 180:
                break
        if cost > 180:
            break
    return dict(
        case=i,
        geometry=geometry,
        params=CASES[i],
        arm=arm,
        sequence=seq,
        seconds=cost,
        setup=setup,
        observer=now() - start - cost,
        bill=ctl.bill(),
        rss=m.rss(),
        source=sha(__file__),
        freeze=sha(HERE / "frozen.sha256"),
    )


def jobs():
    for i in (4, 7, 1, *range(10, 16)):
        for a in ARMS:
            yield i, a, "fixed"
    for i in (*range(10, 16), 0, 4, 7, 1, 5, 8, 2, 6, 9, 3, 16, 17):
        for a in ARMS:
            if i < 10 and a == "adaptive":
                continue
            yield i, a, "auto"
    for i in (4, 1):
        for a in ["none", "instant"]:
            yield i, a, "auto"
    for i in (0, 4, 1):
        for a in ["adaptive", "joint"]:
            yield i, a, "nocut"


def path(i, arm, geometry):
    if i < 10 and geometry == "auto" and arm == "adaptive":
        return HERE / "reproduction" / f"{i}.json.gz"
    return HERE / "paths" / f"{i}-{arm}-{geometry}.json.gz"


def trial(i, arm, geometry):
    # Auxiliary refit at every factor. At N<=7 every physical cut fits 64.
    split = original.split

    def full(z, w, cap, cut, allowance):
        return split(z, w, 128, 0.0, 0.0)

    context = patch.object(original, "split", full) if geometry == "nocut" else nullcontext()
    with context:
        return run(i, arm, geometry)


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    (HERE / "paths").mkdir(exist_ok=True)
    shard, count = map(int, sys.argv[1:3])
    for j, job in enumerate(jobs()):
        if j % count != shard or path(*job).exists():
            continue
        a = trial(*job)
        save(path(*job), a)
        last = a["sequence"][-1]
        print(
            job,
            a["seconds"],
            a["observer"],
            a["rss"],
            last["post"],
            last.get("continuous"),
            max(max(r["post"], r.get("continuous", 0)) for r in a["sequence"]),
            flush=True,
        )
