"""Fresh-process paired measurements. No graded input is retried."""

import gzip, json, sys, subprocess, threading, os
from itertools import product
from pathlib import Path
from time import perf_counter as now
import numpy as np
from .solver import Adaptive
from .mesh import sha, HERE
from .isolated.baseline import src, measure, observe, old

CASES = [
    (9, v, t, p, "timing") for v, t, p in product((0.43, 1.18, 2.35), (0.035, 0.085), (0.12, 0.41))
]


def jobs():
    for rep in range(2):
        for i in range(len(CASES)):
            for arm in ["joint", "wide"][:: (-1 if (rep + i) % 2 else 1)]:
                yield rep, i, arm


def one(i, arm):
    threading.Thread(target=old.watchdog, daemon=True).start()
    row = CASES[i]
    y, j, ops, prep, refs = src.prepare(row, None)
    digest = src.digest(y)
    path, m, g = measure(lambda: Adaptive(9, arm=arm, y=y), y, j, ops)
    stamp = now()
    observer = src.Observer(row, j, ops, y, refs)
    m = observe(observer, path, m, g)
    assert digest == src.digest(y)
    return dict(
        row=row,
        arm=arm,
        digest=digest,
        prep=prep,
        observer=now() - stamp,
        margin=observer.margin,
        windows=observer.windows,
        inputs=observer.inputs,
        solver=m,
        rss=old.rss(),
        pid=os.getpid(),
        source=sha(__file__),
        freeze=sha(HERE / "frozen.sha256"),
    )


def run(folder):
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    for rep, i, arm in jobs():
        f = folder / f"{rep}-{i}-{arm}.json"
        if not f.exists():
            res = subprocess.run(
                [sys.executable, "-Bu", "-m", __spec__.name, str(i), arm],
                capture_output=True,
                text=True,
            )
            if res.returncode:
                print(res.stderr, file=sys.stderr)
                row = dict(stop=res.returncode)
            else:
                row = json.loads(res.stdout)
            row.update(rep=rep, i=i, arm=arm)
            f.write_text(json.dumps(row, allow_nan=False))
        rec = json.loads(f.read_text())
        records.append(rec)
        m = rec.get("solver", {})
        print(
            rep,
            i,
            arm,
            m.get("seconds"),
            m.get("post"),
            m.get("split_rank"),
            m.get("chosen_r"),
            rec.get("stop"),
            flush=True,
        )
    (HERE / "timing.json.gz").write_bytes(
        gzip.compress(json.dumps(records, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(
            json.dumps(
                one(int(sys.argv[1]), sys.argv[2]), default=lambda x: x.item(), allow_nan=False
            )
        )
    else:
        run(Path(sys.argv[1]))
