"""Isolate the fixed-window opening, collective correction and rank truncation."""

import csv
from pathlib import Path
from time import perf_counter
from ..vacuum_spatial_tdvp.observers import score
from .spin_open import opening


def main():
    rows = []
    for n in (4, 6, 8, 16, 32, 64, 96):
        for width in (2, 3, 4) if n <= 8 else (3,):
            for h in (2**-10, 2**-14) if n <= 8 else (2**-16,):
                for collective in (False, True):
                    cap = 10 if n <= 8 else 5
                    tick = perf_counter()
                    x, _, r = opening(n, h, cap, width, cap, collective)
                    elapsed = perf_counter() - tick
                    q = score(
                        "s120", h, x, basis="x", dense_limit=8, sector_limit=n + 1
                    )
                    rows.append(
                        dict(
                            n=n,
                            t=h,
                            cap=cap,
                            window=width,
                            collective=collective,
                            negative_upper=r["negative_upper"],
                            lower=q["signed_lower"],
                            upper=q["signed_upper"],
                            seconds=elapsed,
                        )
                    )
    path = Path(__file__).with_name("results") / "spin" / "openings.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
