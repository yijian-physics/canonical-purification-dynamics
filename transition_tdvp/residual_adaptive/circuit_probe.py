"""OFFLINE ONLY. Positive-root and causal-prediction circuit probes, no solver feedback."""

import csv
import gzip
import os
from pathlib import Path
import resource
import sys
import numpy as np

from ..adaptive_bond_scaling.design import design, path, roots
from ..accumulation_control import lift
from ..accumulation_control.worker import operation, channel
from ..adaptive_drive.adaptive import make
from ..interacting_scaling.pilot import chart
from ..multilayer_scaling.worker import load
from .circuit import circuit, schmidt, common, norm, optimum, truncate

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("RA_OUT", HERE / "data"))
ARCHIVE = HERE.parent / "adaptive_bond_scaling/data"


def memory():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 2**10
    )


def reference(case, n, event):
    """Expand independent spin observer coordinates only at the grading boundary."""
    x = np.load(roots(case) / f"{event}.npy", allow_pickle=False)
    w = np.arange(1 << (n - 1))
    even = np.sort(w ^ (w << 1))
    a = np.zeros((1 << n, 1 << n), complex)
    a[np.ix_(even, even)] = x
    axes = [i for j in range(n) for i in (j, n + j)]
    paired = a.reshape((2,) * (2 * n)).transpose(axes).reshape(1, -1, 1)
    z = chart(paired, n, True).ravel()
    assert abs(norm(z) - 1) < 1e-10
    return z


def expand(cores):
    a = np.ones((1, 1))
    for b in cores:
        a = (a @ b.reshape(len(b), -1)).reshape(-1, b.shape[2])
    return a


def local_prediction(ctrl, e, w=6):
    a = lift.clone(ctrl.a)
    j = e["j"]
    left = min(max(0, j - (w - 3) // 2), len(a.tensors) - w)
    a.move_center(left)
    pr = lift.predict(a, left, w, j, channel(operation(j, "xx"), e["q"]))
    delta = pr.t - pr.b
    if pr.q is not None:
        delta = delta @ pr.q.T
    block = pr.x + delta.reshape(4**w, len(pr.x), -1).transpose(1, 0, 2)
    return expand(a.tensors[:left] + [block] + a.tensors[left + w :]).ravel()


def unfold(z, left, w):
    return z.reshape(4**left, 4**w, -1).transpose(1, 0, 2).reshape(4**w, -1)


def restore(z, left, w):
    return z.reshape(4**w, 4**left, -1).transpose(1, 0, 2).ravel()


def emit(meta, x, y, t, depths=(3, 6), n_split=None, peeling=False):
    w, n = meta["width"], meta["n"]
    a, b, q, om = common(x, t)
    opt = optimum(a, b)
    assert om < 1.0e-9
    oracle = meta["target"] == "oracle"
    if meta["incoming"] == "exact" and oracle:
        assert abs(opt - meta["best_exact"]) < 1e-7, (meta, opt)
    for z, r in schmidt(a, b, w) if peeling else circuit(a, b, w, depths):
        assert r["span"] == w and r["fit"] + 1e-8 >= opt
        u = z @ q.T
        pre = norm(u - y)
        assert abs(norm(u - t) - r["fit"]) < 1e-8
        for cap in (32, 1024):
            v = restore(u, meta["left"], w)
            out, s = truncate(v, n_split or n, 0.0015, cap)
            post = norm(unfold(out, meta["left"], w) - y)
            assert abs(post - pre) <= s["compression"] + 1e-9
            yield dict(
                **meta,
                full_chain=int(n == w),
                exterior=q.shape[1],
                omitted=om,
                optimum=opt,
                shift=norm(x - y),
                prediction_error=norm(y - t),
                pre=pre,
                post=post,
                **r,
                **s,
                rss_mib=memory(),
            )


def dense(case, events, peeling=False):
    n, v, p, schedule = design(case)
    records = {}
    with gzip.open(ARCHIVE / "windows.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if row["case"] == case and row["best"] == "1":
                records[int(row["event"]), int(row["width"])] = (
                    int(row["left"]),
                    float(row["floor"]),
                )
    ctrl = make(load(path(case)), dict(bath=0.0015), M=sum(e["op"] == "bath" for e in schedule))
    for e in schedule:
        i = e["event"]
        if i in events:
            x = reference(case, n, i - 1)
            y = reference(case, n, i)
            u = expand(ctrl.a.tensors).ravel()
            assert abs(norm(u) - 1) < 1e-9
            for w in sorted({min(n, t) for t in (6, 8, 10, 11)}):
                l, best = records[i, w]
                for source, name in [(x, "exact"), (u, "baseline")]:
                    meta = dict(
                        case=case,
                        n=n,
                        v=v,
                        p=p,
                        event=i,
                        k=e["k"],
                        layer=e["layer"],
                        j=e["j"],
                        width=w,
                        left=l,
                        incoming=name,
                        target="oracle",
                        best_exact=best,
                        in_error=norm(source - x),
                    )
                    b = unfold(y, l, w)
                    yield from emit(meta, unfold(source, l, w), b, b, peeling=peeling)
            if n == 9:
                w = 8
                l = min(max(0, e["j"] - (w - 3) // 2), n - w)
                t = local_prediction(ctrl, e)
                meta.update(left=l, width=w, target="local", best_exact=records[i, w][1])
                yield from emit(
                    meta, unfold(u, l, w), unfold(y, l, w), unfold(t, l, w), peeling=peeling
                )
        if i >= max(events):
            break
        ctrl.step_map(e, 0.001)


def wider(peeling=False):
    """N=13. Hold the right exterior in a shared orthonormal frame."""
    from ..adaptive_bond_scaling.large import Observer
    from ..adaptive_drive.adaptive import initial

    obs = Observer(13)
    obs.bath(0, 0.5)
    obs.bath(2, 0.5)
    a, _ = initial(obs.root, 1.0e-10)
    obs.bath(4, 0.5)
    b, _ = initial(obs.root, 1.0e-10)
    for w in (8, 10):

        def suffix(c):
            ts = c.tensors[w:]
            return np.stack(
                [expand([ts[0][i : i + 1]] + ts[1:]).ravel() for i in range(len(ts[0]))]
            )

        u, v = suffix(a), suffix(b)
        _, s, vh = np.linalg.svd(np.vstack((u, v)), full_matrices=False)
        q = vh[s > 1.0e-10].T
        assert q.shape[1] == 4 and norm(s[4:]) < 1.0e-9
        x = expand(a.tensors[:w]) @ (u @ q)
        y = expand(b.tensors[:w]) @ (v @ q)
        assert abs(norm(x) - 1) + abs(norm(y) - 1) < 1.0e-9
        with gzip.open(ARCHIVE / "dimer_windows.csv.gz", "rt") as f:
            best = min(
                float(r["d"])
                for r in csv.DictReader(f)
                if (r["n"], r["p"], r["event"], r["width"]) == ("13", "0.5", "3", str(w))
            )
        meta = dict(
            case="13bhalf",
            n=13,
            v=0.0,
            p=0.5,
            event=3,
            k=3,
            layer=1,
            j=4,
            width=w,
            left=0,
            incoming="exact",
            target="oracle",
            best_exact=best,
            in_error=0.0,
        )
        yield from emit(meta, x, y, y, n_split=w + 1, peeling=peeling)


def run(rows, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("w") as f:
        out = None
        for row in rows:
            if out is None:
                out = csv.DictWriter(f, fieldnames=list(row))
                out.writeheader()
            out.writerow(row)
            f.flush()
            if row["cap"] != 32:
                print(
                    *(row[k] for k in ("case", "event", "width", "depth", "incoming", "target")),
                    *(
                        round(row[k], 6)
                        for k in ("in_error", "optimum", "pre", "post", "seconds", "rss_mib")
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    dest, case, *events = sys.argv[1:]
    peeling = "--peel" in events
    if peeling:
        events.remove("--peel")
    run(
        wider(peeling) if case == "13bhalf" else dense(case, list(map(int, events)), peeling),
        Path(dest),
    )
