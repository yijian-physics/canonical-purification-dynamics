"""Independent coarse parity-block witnesses on saved large-ring trajectories."""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from .scaling_observer import OUT, MARKS, independent_histograms, witness
from .scaling_fit_score import unpack


def parity_count_pmf(cores, order, size, offset=0):
    """Born law of the number of disjoint odd-parity contiguous blocks."""
    n = len(cores)
    if n % size or size < 1:
        raise ValueError("block size must divide the ring")
    groups = ((np.asarray(order) - offset) % n) // size
    last = {int(g): j for j, g in enumerate(groups)}
    # Pending masks use Python integers, so a 256-site ring needs no large index array.
    bins = n // size + 1
    env = {0: np.ones((1, 1, 1))}
    for j, (core, g) in enumerate(zip(cores, groups)):
        mark = 1 << int(g)
        complete = j == last[int(g)]
        next_env = {}
        for pending, old in env.items():
            for s in (0, 1):
                active = pending ^ (mark if s else 0)
                bit = int(complete and bool(active & mark))
                dest = active & ~mark if complete else active
                val = core[:, s].T @ old @ core[:, s]
                if dest not in next_env:
                    next_env[dest] = np.zeros(
                        (len(old) + int(complete), val.shape[1], val.shape[2])
                    )
                next_env[dest][bit : bit + len(old)] += val
        env = next_env
    p = np.maximum(env[0].reshape(bins), 0)
    return p / p.sum()


def scan(n, alpha, prep, root, samples, refresh=False):
    sizes = (2, 4, 8, 16)
    pairs = [
        (size, offset) for size in sizes if n % size == 0 for offset in (0, size // 2)
    ]

    def statistic(words):
        hist = {}
        for size, offset in pairs:
            blocks = np.roll(words, -offset, axis=1).reshape(samples, -1, size)
            m = np.bitwise_xor.reduce(blocks, axis=-1).sum(axis=1).astype(int)
            hist[f"{size}/{offset}"] = np.bincount(m, minlength=n // size + 1).tolist()
        return hist

    seed = 950381 + int(1e3 * alpha) + n + (prep == "pairs")
    path = OUT / f"scaling_blockmc_n{n}_a{alpha:g}_{prep}_m{samples}.json"
    if path.exists() and not refresh:
        hist = json.loads(path.read_text())["hist"]
    else:
        hist = independent_histograms(
            n, alpha, prep, samples, seed, [t for t in MARKS if t <= 8], statistic
        )
        path.write_text(
            json.dumps(
                dict(
                    n=n, alpha=alpha, prep=prep, seed=seed, samples=samples, hist=hist
                ),
                separators=(",", ":"),
            )
            + "\n"
        )
    rows = []
    for f in sorted(root.glob("t*.npz"), key=lambda f: float(f.stem[1:])):
        t = float(f.stem[1:])
        if str(t) not in hist:
            continue
        x, order = unpack(f)
        bounds = {}
        for size, offset in pairs:
            key = f"{size}/{offset}"
            bounds[key] = witness(
                hist[str(t)][key],
                parity_count_pmf(x, order, size, offset),
                point_risk=1e-9 / len(pairs),
            )
        rows.append(dict(t=t, lower=max(bounds.values()), bounds=bounds))
    if not rows:
        raise ValueError("missing reference clocks")
    peak = max(r["lower"] for r in rows)
    out = (
        OUT
        / f"scaling_blocks_{root.name}{'_m' + str(samples) if samples != 65536 else ''}.json"
    )
    out.write_text(
        json.dumps(
            dict(trajectory=root.name, reference=path.name, peak_lower=peak, rows=rows),
            separators=(",", ":"),
        )
        + "\n"
    )
    print(out.name, peak, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("n", type=int)
    p.add_argument("alpha", type=float)
    p.add_argument("prep")
    p.add_argument("root", type=Path)
    p.add_argument("--samples", type=int, default=65536)
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    scan(args.n, args.alpha, args.prep, args.root, args.samples, args.refresh)
