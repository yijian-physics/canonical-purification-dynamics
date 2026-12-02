"""Offline spatial Schmidt obstruction for the exact canonical roots at matched times."""

import csv
from pathlib import Path
import numpy as np
from .observers import _dense_root
from .control import interleave
from ..coherent_long_time.pump import PumpRoot, basis_rows
from ..coherent_long_time.pump_schmidt import cut_minorities, cut_lower_bound

OUT = Path(__file__).parent / "results" / "rank_floors.csv"
CAPS = (2, 4, 8, 12, 16, 24, 32, 48, 64, 128)
TIMES = (1 / 1024, 0.01, 0.05, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def pump_cuts(n, t):
    root = PumpRoot.vacuum(n).advance(t)
    a, b = root.pairs()
    u = basis_rows(n, np.arange(n))
    orbitals = np.empty((2 * n, n))
    orbitals[::2], orbitals[1::2] = u * b, u * a
    probabilities = cut_minorities(orbitals)
    return {cap: cut_lower_bound(probabilities, cap) for cap in CAPS}


def dense_cuts(model, n, t):
    v = interleave(_dense_root(model, n, t), n)
    # Both chains and the references are invariant under spatial reflection.
    spectra = [
        np.linalg.svd(v.reshape(4**i, -1), compute_uv=False)
        for i in range(1, n // 2 + 1)
    ]
    return {cap: max(np.linalg.norm(s[cap:]) for s in spectra) for cap in CAPS}


def main():
    rows = []
    for model, sizes in (
        ("pump", (4, 6, 8, 10, 12, 16, 24, 32, 64)),
        ("s120", (4, 6, 8, 10)),
    ):
        for n in sizes:
            for t in TIMES:
                lows = pump_cuts(n, t) if model == "pump" else dense_cuts(model, n, t)
                for cap, lower in lows.items():
                    rows.append(
                        dict(model=model, n=n, t=t, cap=cap, signed_lower=lower)
                    )
        with OUT.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(len(rows), "cut bounds")


if __name__ == "__main__":
    main()
