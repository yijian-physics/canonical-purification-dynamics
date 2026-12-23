"""Exact small-chain reference, full path logs and finite-exposure copies."""

from pathlib import Path
import json, gzip, resource, sys, time
import numpy as np

from .direct import (
    initialize,
    schedule,
    apply,
    entropy,
    indices,
    loss,
    local,
    start,
    unfold,
    grid,
    TIMES,
    Op,
)
from ...dynamical_markov.lift_prefix import optimum

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
EXPOSURE = 1 / 8
WIDTHS = [4, 6, 8]


def root(r):
    x = np.zeros_like(r)
    for k in indices(len(r).bit_length() - 1):
        i = k[:, None], k
        p, u = np.linalg.eigh(r[i])
        assert min(p) > -1e-10
        x[i] = (u * np.sqrt(np.maximum(p, 0))) @ u.conj().T
    return x


def probe(r, n, v, t, s0):
    j = n // 2 - 1
    op = Op("mix", j, 2, -0.5 * np.expm1(-2 * EXPOSURE))
    b = apply(r, op)
    x, y = root(r), root(b)
    ds = entropy(b) - s0
    a = {
        "time": t,
        "j": j,
        "exposure": EXPOSURE,
        "probability": op.arg,
        "motion": float(np.linalg.norm(y - x)),
        "L": {},
        "opt": {},
    }
    for w in WIDTHS:
        if w < n:
            l = start(n, j, 2, w)
            a["L"][str(w)] = loss(r, b, n, op, ds, w)
            a["opt"][str(w)] = float(optimum(unfold(x, n, l, w), unfold(y, n, l, w)))
    a.update(
        vacuum=float(np.sqrt(max(0.0, 2 - 2 * x[0, 0].real))), purity=float(np.linalg.norm(r) ** 2)
    )
    return a


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def path(n, v, case):
    screened = case in ("screen", "blind")
    step = 0.0025 if case == "control" else 0.025
    clocks = (
        TIMES[:4]
        if case == "control"
        else TIMES + ([3.0] if case in ("screen", "bare") and n <= 7 else [])
    )
    starttime = time.monotonic()
    cpu = time.process_time()
    r = np.zeros((1 << n, 1 << n), complex)
    r[0, 0] = 1.0
    other = r.copy()
    seq, probes = [], []
    s = 0.0
    stopped = False
    for t, h, c in [(0.0, 0.0, False), *grid(clocks, step)]:
        ops = initialize(n, screened) if not t else schedule(n, v, h, screened)
        for i, op in enumerate(ops):
            b = apply(r, op)
            if op.kind in ("mix", "xnoise", "znoise"):
                z = entropy(b)
                d = {str(w): loss(r, b, n, op, z - s, w) for w in WIDTHS if w < n}
                assert min(d.values()) > -1e-10
                seq.append(dict(time=t, dt=h, i=i, j=op.j, kind=op.kind, p=op.arg, ds=z - s, L=d))
                s = z
            if op.kind != "zz" and v:
                other = apply(other, op)
            r = b
            if rss() > 2000 or time.monotonic() - starttime > 410:
                stopped = True
                break
        if stopped:
            break
        if c:
            a = probe(r, n, v, t, s)
            a["uncoupled"] = float(np.linalg.norm(root(r) - root(other))) if v else 0.0
            probes.append(a)
            print(
                case,
                n,
                v,
                t,
                len(seq),
                round(time.monotonic() - starttime, 3),
                max(q["L"][str(min(6, n - 1))] for q in seq),
                a["uncoupled"],
                flush=True,
            )
    return dict(
        n=n,
        v=v,
        case=case,
        h=step,
        clocks=clocks,
        status="limit" if stopped else "complete",
        seq=seq,
        finite=probes,
        seconds=time.monotonic() - starttime,
        cpu=time.process_time() - cpu,
        rss=rss(),
    )


def run(n, v, case):
    RAW.mkdir(exist_ok=True)
    f = RAW / f"{case}-{n}-{v:g}.json.gz"
    if f.exists():
        return
    result = path(n, v, case)
    with f.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    if sys.argv[1] == "control":
        for v in [0.45, 1.4]:
            run(7, v, "control")
    elif sys.argv[1] == "blind":
        run(7, 0.83, "blind")
    else:
        for n in map(int, sys.argv[1:]):
            for c in ("screen", "bare"):
                for v in (1.4, 0.5, 0.0):
                    run(n, v, c)
