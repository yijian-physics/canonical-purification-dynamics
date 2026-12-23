"""Exposure runner for published adaptive and unmodified rank-controlled S-II-P."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import patch
import numpy as np
from ...adaptive_support_bond_lift.scramble import baseline as archive, frames as geom, run as ref
from ...adaptive_support_bond_lift.scramble.baseline import obs, old

HERE = Path(__file__).resolve().parent
PRIMARY = ("adaptive", "ranked")
SEEDS = (709381, 709382, 709383)
NEW_MODES = (
    ("interacting", "preserve"),
    ("interacting", "change"),
    ("matched", "preserve"),
    ("matched", "change"),
    ("far9", "preserve"),
    ("extended", "preserve"),
    ("far7", "preserve"),
    ("bridge_low", "preserve"),
    ("early", "change"),
)


def inventory(held):
    if not held:
        yield from ref.inventory()
        for seed in geom.SEEDS:
            yield "pad", "far9", "preserve", seed
    else:
        for seed in SEEDS:
            for name, mode in NEW_MODES:
                yield "fresh", name, mode, seed
            yield "padfresh", "far9", "preserve", seed


def frames(group, name, mode, seed):
    if group in ("pad", "padfresh"):
        with patch.object(obs, "INTERACTION", geom.MATCH):
            for values in geom.frames(name, mode, seed):
                if values[1] in (0, 16):
                    yield values
    else:
        yield from geom.frames(name, mode, seed)


def source():
    hs = ref.source()
    hs[str(Path(__file__).relative_to(HERE.parents[2]))] = sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    return hs


def score(arm, trial, o, h, common, prep, margin):
    f = o.f
    path, g, r = trial
    stamp = old.tick()
    r["arm"] = arm
    if arm != "ranked":
        options = r["entry"]["trials"] if g is not None else r["failed"][-1]["trials"]
        r["windows"] = {str(t["w"]): f.geometry(t["w"]) for t in options}
        if g is not None:
            r.update(ref.diagnose(o, r, g))
    return archive.result(r, path, o, h, prep, margin, stamp, common)


def cachepath(folder, group, name, mode, seed, d):
    return folder / f"{group}-{name}-{mode}-{seed}-{d}.npz"


def launch(folder, group, name, mode, seed):
    init = {}
    src = source()
    for f, d, ops, prep, err in frames(group, name, mode, seed):
        h = old.digest(f.raw)
        if name in ("interacting", "matched", "far9"):
            np.savez_compressed(cachepath(folder, group, name, mode, seed, d), *f.raw)
        stamp = old.tick()
        o = obs.Observe(f, init)
        info = geom.initial(o)
        margin = 2e-6 * len(f.x) + 2e-8 + err
        common = f.observation + old.tick() - stamp
        rows = []
        for arm in PRIMARY[:: (-1 if seed % 2 else 1)]:
            result = ref.trials("joint" if arm == "adaptive" else "ranked", f.raw, f.j)
            rows.append(score(arm, result, o, h, common if not rows else 0.0, prep, margin))
            del result
        print(
            group,
            name,
            mode,
            seed,
            d,
            [(r["arm"], r["decision"], round(r["cost"], 3)) for r in rows],
            flush=True,
        )
        yield archive.record(group, name, mode, seed, f, d, ops, prep, err, h, o, rows, src, info)


def run(module, launch):
    assert __debug__ and all(
        os.environ.get(k) == "1"
        for k in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
    )
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("phase", choices=("replay", "held"))
    p.add_argument("idx", nargs="?", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--pack", action="store_true")
    args = p.parse_args()
    tag = module.split(".")[-1] + "-" + args.phase
    jobs = list(inventory(args.phase == "held"))

    def dest(i):
        return old.destination(tag, i, args.folder)

    if args.pack:
        old.write(
            HERE / (tag + ".jsonl.gz"), (r for i in range(len(jobs)) for r in old.read(dest(i)))
        )
    elif args.idx is not None:
        threading.Thread(target=old.watchdog, daemon=True).start()
        old.write(dest(args.idx), launch(args.folder, *jobs[args.idx]))
    else:
        args.folder.mkdir(parents=True, exist_ok=True)
        for i in range(len(jobs)):
            if i % args.parts == args.shard and not dest(i).exists():
                subprocess.run(
                    [sys.executable, "-Bu", "-m", module, str(args.folder), args.phase, str(i)],
                    check=True,
                )


if __name__ == "__main__":
    run(__spec__.name, launch)
