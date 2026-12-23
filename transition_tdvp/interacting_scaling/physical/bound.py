"""Rigorous-in-exact-arithmetic enclosing losses by entropy production."""

import gzip, json, sys, time
import numpy as np
from .direct import apply, local, entropy, start, Op, schedule, grid, TIMES, indices
from .measure import rss, RAW, EXPOSURE
from .pauli import Train


def value_log(a):
    out = np.zeros_like(a)
    S = 0.0
    n = len(a).bit_length() - 1
    smallest = 1.0
    for k in indices(n):
        i = k[:, None], k
        p, u = np.linalg.eigh(a[i])
        smallest = min(smallest, p[0])
        assert p[0] > 0.0
        lp = np.log(p)
        out[i] = (u * lp) @ u.conj().T
        S -= p @ lp
    return float(S), out, smallest


def gain(a, op, e):
    d = len(a)
    s, g, m = value_log(a)
    t, k, _ = value_log(apply(a, op))
    grad = g - apply(k, op)
    grad.flat[:: d + 1] -= np.trace(grad) / d
    radius = np.linalg.norm(grad) / np.sqrt(d) * e + 2.0e-12
    rem = e**2 / (d * max(m - e / np.sqrt(d), 1e-300)) if m > e / np.sqrt(d) else 1.0
    return float(t - s), float(radius), min(float(rem), 1.0)


def sample(q, op, width=8):
    l = start(q.n, op.j, op.width, width)
    r = q.window(l, width)
    # Off-block components are orthogonal to the exact matrix.
    ki, kj = indices(width)
    r[ki[:, None], kj] = 0.0
    r[kj[:, None], ki] = 0.0
    r = (r + r.conj().T) * 0.5
    r.flat[:: len(r) + 1] += (1.0 - np.trace(r)) / len(r)
    g = {}
    err = q.error + 2e-9
    for w in (width, 6, 4):
        o = start(q.n, op.j, op.width, w)
        if str(w) in g:
            continue
        a = r if w == width else local(r, width, o - l, w)
        g[str(w)] = gain(a, Op(op.kind, op.j - o, op.width, op.arg), err)
    return g


def run(n, v, rank, tol, width, suffix):
    f = RAW / f"TT{suffix}-{n}-{v:g}-{rank}-{width}.json.gz"
    if f.exists():
        return
    wall = time.monotonic()
    cpu = time.process_time()
    q = Train(n, tol, rank)
    seq = []
    finite = []
    status = "complete"
    for t, h, c in grid(TIMES, 0.025):
        for i, op in enumerate(schedule(n, v, h, True)):
            if op.kind in ("mix", "xnoise", "znoise"):
                g = sample(q, op, width)
                seq.append(
                    dict(time=t, dt=h, i=i, j=op.j, kind=op.kind, p=op.arg, err=q.error, g=g)
                )
            q.step(op)
            if time.monotonic() - wall > 410 or rss() > 2000:
                status = "limit"
                break
        if status == "limit":
            break
        if c:
            op = Op("mix", n // 2 - 1, 2, -0.5 * np.expm1(-2 * EXPOSURE))
            finite.append(dict(time=t, err=q.error, g=sample(q, op, width)))
        # Every nonidentity Pauli coefficient experiences X or Z contraction.
        q.error *= np.exp(-2 * h)
        print(
            n,
            v,
            t,
            len(seq),
            q.maxrank,
            q.error,
            round(time.monotonic() - wall, 2),
            rss(),
            flush=True,
        )
    result = dict(
        n=n,
        v=v,
        tol=tol,
        rank=rank,
        width=width,
        seq=seq,
        finite=finite,
        status=status,
        rss=rss(),
        cpu=time.process_time() - cpu,
        seconds=time.monotonic() - wall,
        bond=q.maxrank,
    )
    with f.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print(stats(result), flush=True)


def stats(r):
    n = r["n"]
    w = str(r["width"])
    s = np.array([q["g"][w] for q in r["seq"]])
    a, b, c = s.T
    budget = n * (np.log(2) + 0.7 * np.log(0.7) + 0.3 * np.log(0.3))
    excess = budget - sum(a - b)
    e0 = budget - sum(a)
    out = dict(
        n=n,
        v=r["v"],
        width=w,
        rank=r["rank"],
        status=r["status"],
        raw=e0,
        residual=excess,
        err=sum(b),
    )
    for u in ("4", "6", w):
        x, y, z = np.array([q["g"][u] for q in r["seq"]]).T
        extra = np.maximum(0, a - b - (x - y))
        lower = np.maximum(0, a - b - (x + y + z))
        out[u] = dict(
            max_lower=max(lower),
            max_upper=excess + max(extra),
            sum_lower=sum(lower),
            sum_upper=budget - sum(x - y),
            sqrt_lower=sum(np.sqrt(lower)),
            sqrt_upper=sum(np.sqrt(extra)) + np.sqrt(max(0.0, len(extra) * excess)),
        )
    return out


if __name__ == "__main__":
    run(
        int(sys.argv[1]),
        float(sys.argv[2]),
        int(sys.argv[3]),
        float(sys.argv[4]),
        int(sys.argv[5]),
        sys.argv[6] if len(sys.argv) > 6 else "",
    )
