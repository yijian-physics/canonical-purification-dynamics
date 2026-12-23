"""Independent spin observer. Replay accepted gates without any split as a drift control."""

from pathlib import Path
import gzip, hashlib, json, sys, threading
from time import perf_counter as now
import numpy as np
from ..context_corrected_lift.drift import act, m
from .solver import Adaptive, Revised, old, norm

HERE = Path(__file__).resolve().parent
CASES = [(5, 64.0, 0.2, 0.0025)] + [
    (7, v, t, h) for v, t in ((4.0, 2.0), (1.15, 0.63), (2.7, 1.1)) for h in (0.05, 0.025, 0.0125)
]


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def mesh(i):
    n, v, t, h = CASES[i]
    times = [t] + ([a for a in (0.001, 0.01, 0.2, 0.5, 1.0) if a < t] if n == 7 else [])
    return m.lift.grid(times, h)


def run(i, arm):
    n, v, t, h = CASES[i]
    start = now()
    rho = x = live = uncut = m.ref.rho(n, v, 0.0)
    seq = []
    stamp = now()
    ctl = (Adaptive if arm == "joint" else Revised)(n)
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
            carried = act(uncut - x, n, l, w, g)
            uncut = act(uncut, n, l, w, g)
            pre = act(live, n, l, w, g)
            live = m.matrix(ctl.y.tensors)
            row = dict(
                time=time,
                idx=k,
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


def path(i, arm):
    return HERE / "mesh" / f"{i}-{arm}.json.gz"


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    (HERE / "mesh").mkdir(exist_ok=True)
    for i in range(len(CASES)):
        for a in sys.argv[1:] or ["current", "joint"]:
            f = path(i, a)
            if f.exists():
                continue
            d = run(i, a)
            data = json.dumps(
                d, default=lambda x: x.item(), allow_nan=False, separators=(",", ":")
            ).encode()
            f.write_bytes(gzip.compress(data, compresslevel=5, mtime=0))
            print(
                i,
                a,
                d["seconds"],
                d["observer"],
                d["rss"],
                d["sequence"][-1].get("continuous"),
                max(r["post"] for r in d["sequence"]),
                flush=True,
            )
