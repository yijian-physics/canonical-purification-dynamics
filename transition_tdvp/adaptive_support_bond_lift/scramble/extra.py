"""Comparator runs on the independent sequences."""

import argparse, sys, subprocess, threading
from pathlib import Path
from hashlib import sha256
from . import baseline as b, frames as geom
from .baseline import obs, old, HERE


def source():
    out = b.source()
    for name in ("extra.py", "frames.py", "PLAN.md"):
        out[name] = sha256((HERE / name).read_bytes()).hexdigest()
    return out


def launch(group, name, mode, seed):
    init = {}
    identity = source()
    for f, d, ops, prep, err in geom.frames(name, mode, seed):
        start = old.tick()
        o = obs.Observe(f, init)
        info = geom.initial(o)
        h = old.digest(f.raw)
        margin = 2e-6 * len(f.x) + 2e-8 + err
        common = f.observation + old.tick() - start
        rows = []
        for arm in b.BASE[:: (-1 if seed % 2 else 1)]:
            path, g, r = b.trials(arm, f.raw, f.j)
            stamp = old.tick()
            if g is not None:
                r.update(o.fit(r, g))
            rows.append(b.result(r, path, o, h, prep, margin, stamp, common))
        print(
            group,
            name,
            mode,
            seed,
            d,
            [(z["arm"], z["decision"], round(z["cost"], 4)) for z in rows],
            flush=True,
        )
        yield b.record(group, name, mode, seed, f, d, ops, prep, err, h, o, rows, identity, info)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("idx", nargs="?", type=int)
    p.add_argument("--pack", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()

    def dest(i):
        return old.destination("extra", i, a.out)

    if a.pack:
        old.write(
            HERE / "extra.jsonl.gz",
            (q for i, _ in enumerate(geom.jobs()) for q in old.read(dest(i))),
        )
    elif a.idx is None:
        for i, _ in enumerate(geom.jobs()):
            if i % a.parts == a.shard and not dest(i).is_file():
                subprocess.run(
                    [sys.executable, "-Bu", "-m", __spec__.name, str(a.out), str(i)], check=True
                )
    else:
        threading.Thread(target=old.watchdog, daemon=True).start()
        old.write(dest(a.idx), launch(*list(geom.jobs())[a.idx]))


if __name__ == "__main__":
    main()
