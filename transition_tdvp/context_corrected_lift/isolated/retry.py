"""Standalone double-budget repeats. No primary row can be replaced."""

from pathlib import Path
import argparse
import threading
from time import perf_counter as now
from .baseline import grid, old


def rerun(row, baseline):
    n, v, t, p, kind = row
    start = now()
    a = old.ref.bath_layer(old.ref.rho(n, v, t), p)
    y = old.matrix_to_mpo(old.ref.root(a), n)
    prep = now() - start
    h = old.sha(b"".join(c.tobytes() for c in y.tensors))
    assert h == baseline["digest"]
    j = n // 2 - 1
    path, m = old.run_ranked(y.tensors, j, 16)
    start = now()
    da = old.flip(a, j, 2) - a

    def error(u, z):
        target = old.ref.root(a - 0.5 * old.np.expm1(-2 * u) * da)
        return old.np.linalg.norm(old.matrix(old.tt(z)) - target)

    m["trace"] = [[u, error(u, z)] for u, z in path]
    return dict(
        row=row,
        prep=prep,
        observer=now() - start,
        rss=old.rss(),
        digest=h,
        call=m,
        source=old.sha(Path(__file__).read_bytes()),
        identity=old.verify(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("shard", type=int)
    p.add_argument("parts", type=int)
    args = p.parse_args()
    threading.Thread(target=old.watchdog, daemon=True).start()
    i = 0
    for row in grid():
        if row[-1] != "main":
            continue
        name = old.label(*row) + ".json.gz"
        m = old.read(args.out / "base" / name)
        if m["ranked"]["complete"]:
            continue
        assert m["budget"] == 8
        i += 1
        path = args.out / "retries" / name
        if (i - 1) % args.parts != args.shard or path.exists():
            continue
        result = rerun(row, m)
        old.write(path, result)
        print(i, row, result["call"]["status"], result["rss"], flush=True)
