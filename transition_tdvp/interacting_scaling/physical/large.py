"""Sampled estimates and truncation-aware lower bounds, no full-state claim."""

from .bound import *
from .direct import initialize


def sampled(n, v, cap, tol=1e-9):
    f = RAW / f"sample-{n}-{v:g}-{cap}.json.gz"
    if f.exists():
        return
    wall = time.monotonic()
    cpu = time.process_time()
    q = Train(n, tol, cap)
    seq = []
    j = n // 2 - 1
    status = "complete"
    for t, h, c in grid(TIMES, 0.025):
        for op in schedule(n, v, h, True):
            if op.kind == "mix" and op.j == j:
                seq.append(dict(time=t, j=j, p=op.arg, kind="step", err=q.error, g=sample(q, op)))
            q.step(op)
        q.error *= np.exp(-2 * h)
        if c:
            op = Op("mix", j, 2, -0.5 * np.expm1(-2 * EXPOSURE))
            seq.append(dict(time=t, j=j, p=op.arg, kind="finite", err=q.error, g=sample(q, op)))
            print(n, v, cap, t, q.error, round(time.monotonic() - wall, 2), rss(), flush=True)
        if time.monotonic() - wall > 380 or rss() > 1900:
            status = "limit"
            break
    result = dict(
        n=n,
        v=v,
        rank=cap,
        tol=tol,
        seq=seq,
        status=status,
        rss=rss(),
        cpu=time.process_time() - cpu,
        seconds=time.monotonic() - wall,
        bond=q.maxrank,
    )
    with f.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    for n in [int(x) for x in sys.argv[2:]]:
        for v in (0.5, 1.4, 0.0):
            sampled(n, v, int(sys.argv[1]))
