"""Cold block runs, separate process per attempt. All conversion work is charged."""

import sys, json, hashlib, subprocess
from time import perf_counter as now, process_time
from pathlib import Path
from .galerkin import Block
from ..driver import Small, X, digest, record, initialize, rss

HERE = Path(__file__).resolve().parent
LIMIT = 30.0
ARMS = {
    "jacobi": {},
    "plain": {"jacobi": False},
    "uncached": {"jacobi": False, "cache": False},
    "rebuild": {"jacobi": False, "edges": False},
    "one": {"jacobi": False, "steps": 1},
    "wide": {"jacobi": False, "width": 4},
}
SERIES = {
    "s7v0.5": ["jacobi", "plain", "one", "uncached", "wide"],
    "i7v1.4t0.85": ["jacobi", "plain", "uncached", "one", "wide"],
    "m9v0.65": ["jacobi", "plain"],
    "l7v0.5k6": ["plain", "rebuild"],
    "l7v0.5k2": ["plain", "rebuild"],
}


def source_hash():
    return hashlib.sha256((HERE / "galerkin.py").read_bytes()).hexdigest()


def measure(key, arm):
    t = now()
    q = Small(key)
    y = [x.copy() for x in q.initial]
    initial = digest(y)
    loading = now() - t
    t0 = now()
    r = q.row
    assert 0 < r["p"] <= 0.5 and q.theta == 0
    js = range(0, q.n - 2, 2) if r["kind"] == "layer" else [r["j"]]
    rows = [record(q, y, js[0], 0.0, 0.0, "input")]
    status = "complete"
    cpu = wall = 0.0
    calls = []
    block = None
    for j in js:
        t = now()
        c = process_time()
        try:
            if block is None:
                block = Block(y, **ARMS[arm])
            op = {j: X, j + q.d - 1: X}
            a, info = block.update(op, r["p"], t + LIMIT - wall)
        except TimeoutError:
            status = "budget"
            info = {}
        wall += now() - t
        cpu += process_time() - c
        calls.append(dict(**info, j=j, cumulative=wall, rss=rss()))
        if wall > LIMIT:
            status = "budget"
            break
        if status != "complete":
            break
        import math

        u = 20.0 if r["p"] == 0.5 else -0.5 * math.log1p(-2 * r["p"])
        rows.append(record(q, a, j, u, r["p"], "mix"))
        q.advance(j, r["p"])
        if rows[-1]["upper"] >= 0.01:
            status = "grade"
            break
    assert digest(y) == initial == digest(q.initial)
    peak = max(a["upper"] for a in rows)
    return dict(
        key=key,
        arm=arm,
        opts=ARMS[arm],
        limit=LIMIT,
        load=loading,
        input=initial,
        wall=wall,
        cpu=cpu,
        observer=now() - t0 - wall,
        rss=rss(),
        backend="proper-block",
        calls=calls,
        prefix=rows,
        peak=peak,
        status=status,
        shift=block.shift,
        source=source_hash(),
    )


def dest(key, arm):
    return HERE / "logs" / f"{key}-{arm}.json"


def main():
    if len(sys.argv) > 1:
        initialize()
        key, arm = sys.argv[1:]
        path = dest(key, arm)
        assert not path.exists()
        data = measure(key, arm)
        with path.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False, default=lambda a: a.item())
            f.write("\n")
        print(
            key,
            arm,
            data["status"],
            round(data["peak"], 7),
            round(data["wall"], 3),
            sum(q.get("edge_hits", 0) for q in data["calls"]),
            flush=True,
        )
    else:
        for key, arms in SERIES.items():
            for arm in arms:
                if not dest(key, arm).exists():
                    subprocess.run(
                        [sys.executable, "-Bu", "-m", __package__ + ".run", key, arm], check=True
                    )


if __name__ == "__main__":
    main()
