"""Spatial-MPO control on the same elapsed times as the Gaussian benchmark."""
import argparse
import csv
from pathlib import Path

import numpy as np
from ..offcritical_siip.spatial_rank import pump_tails
from ..pump_scaling.representation import score
from .integrate import Controls, evolve
from .pump import Pump

OUT = Path(__file__).with_name("results")

# n, start, cap, width, iterations, rtol, reference bond
CASES = (
    (16, 4., 24, 1, 16, 2e-4, 96),
    (16, 4., 24, 2, 16, 2e-4, 96),
    (32, 4., 32, 1, 16, 2e-4, 128),
    (64, 4., 40, 1, 16, 2e-4, 128),
    (16, 1., 24, 1, 32, 1e-6, 96),
)


def run(n, start, cap, width, iterations, rtol, ref):
    model = Pump(n=n, start=start, cap=cap, width=width)
    times = start + np.arange(5)*.125
    cfg = Controls(cap=cap, iterations=iterations, rtol=rtol)
    states, stats = evolve(model, times, cfg)
    stats.pop('rejects', None)  # All spatial controls use the fixed grid.
    rows = []
    for t, x in states:
        check = score(x, t, 0., target=.01, initial_bond=ref, max_bond=ref)
        rows.append(dict(n=n, start=start, cap=cap, width=width, t=t, **check))
    return dict(
        n=n, start=start, cap=cap, width=width, iterations=iterations, rtol=rtol,
        **stats, initial_upper=rows[0]['upper'], peak_lower=max(a['lower'] for a in rows),
        peak_upper=max(a['upper'] for a in rows), ref_bond=ref,
        reference_seconds=sum(a['reference_seconds'] for a in rows)
    ), rows


def ranks():
    """Static, unrestricted MPO approximation at the sampled clocks only."""
    for n in (64, 128, 256):
        for start in (1., 4.):
            tails = np.array([pump_tails(n, start + k*.125, 0., 256) for k in range(5)])
            lo = np.sqrt(tails.max(axis=(0, 1)))
            hi = np.sqrt(tails.sum(axis=1).max(axis=0))
            row = dict(n=n, start=start, end=start+.5,
                       necessary=int(np.flatnonzero(lo <= .01)[0])+1,
                       sufficient=int(np.flatnonzero(hi <= .01)[0])+1)
            for cap in (16, 32, 40, 64, 128, 256):
                row[f'floor_{cap}'] = lo[cap-1]
                row[f'upper_{cap}'] = hi[cap-1]
            yield row


def save(name, data):
    OUT.mkdir(exist_ok=True)
    with (OUT / (name+".csv")).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('indices', type=int, nargs='*')
    args = parser.parse_args()
    runs, endpoints = [], []
    for i in args.indices or range(len(CASES)):
        item, rows = run(*CASES[i])
        print(i, item, flush=True)
        runs.append(item)
        endpoints.extend(rows)
    if not args.indices:
        save("pump_spatial", runs)
        save("pump_endpoints", endpoints)
        save("pump_ranks", list(ranks()))


if __name__ == '__main__':
    main()
