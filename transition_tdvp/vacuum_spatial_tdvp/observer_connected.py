"""Stronger signs and distances for the larger stored physical-site S120 roots."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from factor_tdvp.tangent_solver import mpo, tn

from .observers import _dense_root, _state, score


def _reduced_density(tensors, start, width, left, right):
    """Trace out both physical exteriors of an MPDO in the paired-site basis."""
    block = left[start][None, None, :]
    for core in tensors[start : start + width]:
        value = np.einsum(
            "ijl,labr->iajbr",
            block,
            core.reshape(core.shape[0], 2, 2, -1),
            optimize=True,
        )
        block = value.reshape(2 * block.shape[0], 2 * block.shape[1], core.shape[-1])
    return block @ right[start + width]


def local_fidelity_lower(x, t, width=5):
    """Monotonicity under physical partial trace, with the absolute input sign unrestricted."""
    width = min(width, x.n)
    square = mpo.multiply(x, mpo.adjoint(x))
    lengths = [core[:, 0, :] + core[:, 3, :] for core in square.tensors]
    left = [np.ones(1)]
    for value in lengths:
        left.append(left[-1] @ value)
    right = [np.ones(1)]
    for value in reversed(lengths):
        right.append(value @ right[-1])
    right.reverse()
    physical_root = _dense_root("s120", width, t)
    length = tn.norm(x)
    best, best_position = 0.0, 0
    for i in range(x.n - width + 1):
        marginal = _reduced_density(square.tensors, i, width, left, right)
        vals, u = np.linalg.eigh((marginal + marginal.conj().T) * 0.5)
        factor = u * np.sqrt(np.maximum(vals, 0))
        fidelity = np.linalg.svd(physical_root @ factor, compute_uv=False).sum()
        # Binary64 cancellation is amplified when the bound tends to zero.
        lower = np.sqrt(max(0.0, 1 + length**2 - 2 * fidelity - 1e-12))
        if lower > best:
            best, best_position = float(lower), i
    return best, best_position


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument(
        "--times",
        nargs="+",
        type=float,
        default=(2**-10, 2**-8, 2**-6, 0.0625, 0.125, 0.5, 1.0, 2.0, 8.0, 16.0, 32.0),
    )
    parser.add_argument("--sector-limit", type=int, default=1600)
    args = parser.parse_args()
    path = Path(__file__).parent / "results/observer_connected_intervals.csv"
    rows = []
    for src in args.archives:
        with np.load(src, allow_pickle=False) as archive:
            n = int(archive["n"])
            for t in args.times:
                if t not in archive["times"]:
                    continue
                started = perf_counter()
                index = list(archive["times"]).index(t)
                x = _state([archive[f"r{index}_{j}"] for j in range(n)])
                # At intermediate t a low-excitation truncation is often almost
                # the whole unit error. Leave it out once the early window ends.
                limit = args.sector_limit if t <= 0.015625 else 0
                evidence = score("s120", t, x, basis="x", sector_limit=limit)
                lower, pos = local_fidelity_lower(x, t)
                rows.append(
                    dict(
                        archive=src.name,
                        n=n,
                        t=t,
                        bond=x.bond_dimension(),
                        signed_lower=max(lower, evidence["signed_lower"]),
                        signed_upper=evidence["signed_upper"],
                        window_lower=lower,
                        window_start=pos,
                        sector_states=evidence.get("sector_states"),
                        sector_radius=evidence.get("sector_radius"),
                        density_lower=evidence.get("density_lower"),
                        density_upper=evidence.get("density_upper"),
                        seconds=perf_counter() - started,
                    )
                )
                print(
                    n, t, rows[-1]["signed_lower"], rows[-1]["signed_upper"], flush=True
                )
                with path.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                    w.writeheader()
                    w.writerows(rows)


if __name__ == "__main__":
    main()
