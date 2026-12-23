"""Full-basis tests. Signed error, ordinary CMI and individual channel costs."""

import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from .lift import Dense, clock, cycle, rotations, step
from .reference import cmi, populations

OUT = Path(__file__).with_name("results")
RATES = (0.05, 0.44, 0.8, 0.95, 1.0)
PREPS = {"iid": 0.5, "edges": "edges", "dimers": "dimer", "biased": 0.25, "seeded": "seeded",
         "pair": "pair"}


def write(name, rows, dest=OUT):
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / (name + ".csv")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def one_clock(p, n, j, radius, alpha, h=0.125):
    """One exact channel on a positive input. No full root enters a fitted turn."""
    d = 2**radius
    a = cycle(p, j - 1 - radius, n).reshape(d, 8, d, -1)
    kernel = clock(alpha, h)
    table = a.transpose(0, 2, 1, 3).reshape(d*d, 8, -1)
    post = kernel @ table
    x, y = np.sqrt(table), np.sqrt(post)
    marginal = a.sum(axis=3)
    data = {}
    for method in ("plane", "polar"):
        turns = rotations(marginal, kernel, radius, radius, method)
        data[method] = float(np.linalg.norm(turns @ x - y))
    # The best possible rotation leaving the buffer fixed, with full data.
    # A diagnostic only. No oracle is used to propagate any state.
    l, _, rt = np.linalg.svd(y @ x.transpose(0, 2, 1), full_matrices=False)
    data["best_frozen_buffer"] = float(np.linalg.norm((l @ rt) @ x - y))
    before = cmi(p, n, j, radius, 3)
    after = cmi(post.reshape(d, d, 8, -1).transpose(0, 2, 1, 3).ravel(),
                n, radius + 1, radius, 3)
    return dict(single_cmi=cmi(p, n, j, radius), triple_cmi=before,
                loss=before - after, exposure=h, **data)


def diagnostics(dest=OUT):
    rows = []
    for n in (8, 10, 12, 14, 16):
        for alpha in RATES:
            for prep in ("iid", "edges", "dimers"):
                times = (0.0, 0.25, 1.0, 2.0, 4.0, 8.0)
                for t, p in zip(times, populations(n, alpha, times, PREPS[prep])):
                    for j in range(2 if prep == "dimers" else 1):
                        for r in range((n - 2) // 2):
                            rows.append(dict(n=n, alpha=alpha, prep=prep, t=t,
                                             center=j, radius=r, **one_clock(p, n, j, r, alpha)))
            print("CMI", n, alpha, len(rows), flush=True)
    write("locality", rows, dest)


def trajectory(n, alpha, prep, times, targets, method, left, right):
    start = process_time()
    state = Dense(n, PREPS[prep])
    cpu = process_time() - start
    rows = []
    prev = 0.0
    for t, ref in zip(times, targets):
        if t > prev:
            start = process_time()
            step(state, alpha, t - prev, left, right, method)
            cpu += process_time() - start
        x = state.x
        norm = np.linalg.norm(x)
        if not np.isfinite(norm) or abs(norm - 1) > 1e-9:
            raise ArithmeticError("lost normalization")
        rows.append(dict(t=t, signed=np.linalg.norm(x - ref),
                         negative=np.linalg.norm(np.minimum(x, 0)),
                         magnitude=np.linalg.norm(abs(x) - ref), norm=norm))
        prev = t
    return rows, cpu


def settings(n, alpha, prep):
    # Matched symmetric windows followed by selected directional and full controls.
    for method in ("plane", "polar"):
        for r in range(min(3, (n - 3) // 2) + 1):
            yield method, r, r
        if n >= 12:
            yield method, 4, 2
        if n == 12:
            yield method, 4, 4
        if n <= 10 or n == 12 and method == "plane":
            yield method, (n - 3) // 2 + 1, (n - 3) // 2


def grid(dest=OUT):
    summaries, records = [], []
    for n in (8, 12, 16):
        for alpha in RATES:
            for prep in ("iid", "edges", "dimers", "biased"):
                if prep == "biased" and alpha != 1.0:
                    continue
                if n == 16 and alpha not in (0.05, 0.44, 0.8):
                    continue
                for dt, horizon in ((0.25, 8.0), (0.125, 1.0)):
                    if dt == 0.125 and (n != 16 or prep == "biased"):
                        continue
                    times = np.arange(round(horizon / dt) + 1) * dt
                    targets = [np.sqrt(p) for p in populations(n, alpha, times, PREPS[prep])]
                    for method, l, r in settings(n, alpha, prep):
                        if dt == 0.125 and (l, r) not in ((2, 2), (3, 3)):
                            continue
                        case = len(summaries)
                        history, sec = trajectory(n, alpha, prep, times, targets, method, l, r)
                        worst = max(history, key=lambda v: v["signed"])
                        summaries.append(dict(
                            case=case, n=n, alpha=alpha, prep=prep, method=method,
                            left=l, right=r, width=3+l+r, dt=dt, horizon=horizon,
                            peak_one=max(m["signed"] for m in history if m["t"] <= 1),
                            peak=worst["signed"], worst_t=worst["t"],
                            terminal=history[-1]["signed"], cpu_s=sec,
                        ))
                        records.extend(dict(case=case, **row) for row in history)
                    print("evolution", n, alpha, prep, dt, len(summaries), flush=True)
        write("summary", summaries, dest)
        write("trajectories", records, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("diagnostics", "grid"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    (grid if args.part == "grid" else diagnostics)(args.out)
