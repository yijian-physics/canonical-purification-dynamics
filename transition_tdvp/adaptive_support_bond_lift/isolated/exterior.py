"""Offline bond profiles only. Reconstruct each submitted input and its initial gauge."""

import sys, threading
from pathlib import Path
from time import perf_counter
from .campaign import inventory, src, old


def profile(i, row, seed):
    started = perf_counter()
    y, j, _, _, _ = src.prepare(row, seed)
    digest = src.digest(y)
    bonds = [x.shape[-1] for x in y[:-1]]
    a = old.tt(y)
    a.move_center(0)
    a.move_center(j)
    before = [x.shape[-1] for x in a.tensors[:-1]]
    return dict(
        i=i,
        digest=digest,
        input=bonds,
        before=before,
        rss=old.rss(),
        seconds=perf_counter() - started,
    )


def run(folder):
    threading.Thread(target=old.watchdog, daemon=True).start()
    for i, (row, seed) in enumerate(inventory()):
        f = folder / "profiles" / f"{i}.json.gz"
        if f.exists():
            continue
        p = profile(i, row, seed)
        assert p["digest"] == old.read(folder / "base" / f"{i}.json.gz")["digest"], i
        old.write(f, p)
        if i % 24 == 0:
            print(i, p["rss"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
