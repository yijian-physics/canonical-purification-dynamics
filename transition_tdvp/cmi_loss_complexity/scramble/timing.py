"""Additional D=0 vs D=16 alternating pairs, exactly one ranked exposure per process."""

import argparse
from pathlib import Path
import sys
import subprocess
import threading

import numpy as np

from .run import tick, tt, distance, save, digest, trials, watchdog, rss
from .physics import make, sequence, br, HERE, sources, SEEDS
from .extend import EXTRA, Exterior


def jobs():
    for i in range(5):
        for case in ("extended", "bridge_low", "bridge_high"):
            for d in (0, 16) if i % 2 == 0 else (16, 0):
                yield case, int((EXTRA if case == "extended" else SEEDS)[i]), d


def one(case, seed, d):
    sources()
    start = tick()
    if case == "extended":
        rng = np.random.default_rng(seed)
        f = Exterior()
        for h in range(d):
            f.layer(rng, h)
    else:
        f = make(case)
        it = sequence(case, "change", seed)
        for h in range(d + 1):
            f.rotate(next(it))
    err = f.export()
    prep = tick() - start - f.observation
    h = digest(f.raw)
    path, _, rec = trials("ranked", f.raw, f.j)
    stamp = tick()
    assert digest(f.raw) == h
    scores = [distance(tt(y), tt(f.target(u))) for u, y in path]
    margin = len(f.x) * 2e-6 + err + 2e-8
    upper = max(scores) + margin
    return dict(
        case=case,
        seed=seed,
        d=d,
        setup_digest=h,
        final_digest=digest(path[-1][1]),
        prep=prep,
        total=prep + rec["cost"],
        **rec,
        margin=margin,
        upper=upper,
        last=path[-1][0],
        errors=" ".join(f"{x:.14g}" for x in scores),
        rss_mib=rss(),
        observer=f.observation + tick() - stamp,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=int, nargs="?")
    parser.add_argument("--out", type=Path, default=HERE / "data")
    args = parser.parse_args()
    if args.job is None:
        for i in range(len(list(jobs()))):
            if not (args.out / "timing" / f"{i:02d}.csv").exists():
                subprocess.run(
                    [
                        sys.executable,
                        "-Bu",
                        "-m",
                        __package__ + ".timing",
                        str(i),
                        "--out",
                        str(args.out),
                    ],
                    check=True,
                )
    else:
        threading.Thread(target=watchdog, daemon=True).start()
        rec = one(*list(jobs())[args.job])
        save(args.out / "timing" / f"{args.job:02d}.csv", [rec])
        print(rec["case"], rec["seed"], rec["d"], rec["cost"], rec["upper"], flush=True)
