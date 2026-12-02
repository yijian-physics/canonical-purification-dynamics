"""Dense S120 scoring by simultaneous complement/reflection reduction.

The numerical root is supplied as an ordered product of physical-site block
operators, all in the X basis. Only the target is assumed symmetric.
"""

import argparse
import csv
from functools import lru_cache
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from ..coherent_long_time.tdvp import true_scaled_gap


@lru_cache(maxsize=2)
def orbit_geometry(n):
    if not 1 <= n <= 14:
        raise ValueError("the finite-size dense observer supports 1 through 14 spins")
    size = 1 << n
    label = np.arange(size, dtype=np.int32)
    reverse = np.zeros_like(label)
    for shift in range(n):
        reverse |= ((label >> shift) & 1) << (n - 1 - shift)
    variants = np.array([label, label ^ (size - 1), reverse, reverse ^ (size - 1)])
    reps, counts = np.unique(variants.min(axis=0), return_counts=True)
    actions = variants[:, reps]
    quanta = np.zeros(size, dtype=np.int16)
    for bit in range(n):
        stride = 1 << bit
        quanta[stride : 2 * stride] = 1 + quanta[:stride]
    energies = []
    trans = (reps ^ (reps >> 1))[:, None]
    for sites in actions:
        mask = reps[:, None] ^ sites[None, :]
        adjacent = mask & (mask >> 1)
        power = 2 * quanta[mask] + 2 * quanta[adjacent] - 4 * quanta[adjacent & trans]
        energies.append(power.astype(np.uint8))
    return counts, actions, energies


def irrep_roots(n, t):
    if not np.isfinite(t) or t < 0:
        raise ValueError("expected finite nonnegative physical time")
    counts, actions, energies = orbit_geometry(n)
    size = 1 << n
    phase = np.exp(-2 * t * np.arange(4 * n + 1))
    references = []
    residual2 = 0.0
    for a, b in product((1, -1), repeat=2):
        signs = np.array([1, a, b, a * b])
        active = np.all((actions != actions[0]) | (signs[:, None] == 1), axis=0)
        ids = np.flatnonzero(active)
        if not len(ids):
            continue
        weights = np.sqrt(counts[ids] / 4.0)
        rho = np.zeros((len(ids), len(ids)))
        for sign, exponents in zip(signs, energies):
            rho += sign * phase[exponents[np.ix_(ids, ids)]]
        rho *= weights[:, None] * weights[None, :] / size
        # rho is now the normalized physical density block in an orthonormal
        # symmetry basis. No numerical-state symmetry is used.
        val, u = np.linalg.eigh(rho)
        val = np.maximum(val, 0)
        residual2 += np.linalg.norm((u * val) @ u.T - rho) ** 2
        root = (u * np.sqrt(val)) @ u.T
        basis_index = np.zeros(size, dtype=np.int32)
        component = np.zeros(size)
        for sign, images in zip(signs, actions):
            basis_index[images[ids]] = np.arange(len(ids))
            component[images[ids]] = sign / np.sqrt(counts[ids])
        references.append((root, basis_index, component))
    delta = np.sqrt(residual2)
    # Powers-Stormer and a gap-based Sylvester estimate. Algebra evaluates in
    # binary64, including construction of S125 and the symmetry transform.
    radius = size**0.25 * np.sqrt(delta)
    gap = true_scaled_gap(n, t)
    if gap > 0:
        radius = min(radius, np.sqrt(size) * delta / gap)
    return references, float(radius)


def _block_indices(blocks, n):
    shift = n
    words = np.arange(1 << n)
    indices = []
    for block in blocks:
        width = block.shape[0].bit_length() - 1
        if block.shape != (1 << width, 1 << width):
            raise ValueError("expected a square power-of-two physical block")
        shift -= width
        indices.append((words >> shift) & ((1 << width) - 1))
    if shift:
        raise ValueError("physical block widths must cover the chain")
    return indices


def scores(n, t, states, tilesize=64):
    """Score multiple empirical, ordered product roots against one S125 target."""
    started = perf_counter()
    refs, radius = irrep_roots(n, t)
    reference_seconds = perf_counter() - started
    size = 1 << n
    indices = {name: _block_indices(blocks, n) for name, blocks in states.items()}
    squared = dict.fromkeys(states, 0.0)
    for begin in range(0, size, tilesize):
        s = slice(begin, min(size, begin + tilesize))
        exact = np.zeros((s.stop - s.start, size))
        for root, ids, weights in refs:
            exact += (
                root[ids[s, None], ids[None, :]] * weights[s, None] * weights[None, :]
            )
        for name, blocks in states.items():
            dtype = np.result_type(*(a.dtype for a in blocks))
            represented = np.ones(exact.shape, dtype=dtype)
            for block, sites in zip(blocks, indices[name]):
                represented *= block[sites[s, None], sites[None, :]]
            squared[name] += np.linalg.norm(represented - exact) ** 2
    total = perf_counter() - started
    for name, value in squared.items():
        distance = np.sqrt(value)
        yield dict(
            n=n,
            t=t,
            block=name,
            signed_reference_distance=distance,
            signed_lower=max(0.0, distance - radius),
            signed_upper=distance + radius,
            reference_radius=radius,
            largest_irrep=max(len(r) for r, _, _ in refs),
            reference_seconds=reference_seconds,
            scoring_seconds=total - reference_seconds,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, required=True)
    parser.add_argument("--times", nargs="+", type=float, required=True)
    parser.add_argument(
        "--connected", type=Path, help="archived connected X-basis TDVP path"
    )
    parser.add_argument("--widths", nargs="+", type=int, default=(2, 4, 6, 8))
    args = parser.parse_args()
    from .spin import partition
    from .spin_runs import archived

    root = Path(__file__).parent / "results"
    path = root / f"observer_size{args.sites}.csv"
    if args.connected:
        path = root / f"observer_connected_{args.connected.stem}.csv"
    completed = []
    for t in args.times:
        if args.connected:
            from factor_tdvp.tangent_solver import matrix

            from .observers import _state

            with np.load(args.connected, allow_pickle=False) as archive:
                n = int(archive["n"])
                if n != args.sites:
                    raise ValueError("chain length differs from the supplied archive")
                i = list(archive["times"]).index(t)
                tensors = [archive[f"r{i}_{j}"] for j in range(n)]
            cores = [
                z.real if np.iscomplexobj(z) and not np.any(z.imag) else z
                for z in tensors
            ]
            states = {args.connected.stem: [matrix(_state(cores))]}
        else:
            states = {
                w: [archived(k)[0][t] for k in partition(args.sites, w)]
                for w in args.widths
            }
        completed.extend(scores(args.sites, t, states))
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=completed[0], lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(completed)
        print(args.sites, t, completed[-1]["signed_reference_distance"], flush=True)


if __name__ == "__main__":
    main()
