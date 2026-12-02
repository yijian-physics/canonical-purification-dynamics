"""Generate S120 vacuum trajectories first, then score archived physical roots."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from .spin import evolve, partition, physical_mpo

OUT = Path(__file__).parent / "results" / "spin"
SIZES = (2, 3, 4, 5, 6, 7, 8, 10, 16, 32, 64, 128, 256, 512)
WIDTHS = (1, 2, 3, 4, 6, 8)


def slug(width, mesh, opening):
    return f"b{width}_mesh{mesh:g}_h{opening:.8g}"


def produce(width, mesh=1.0, opening=2**-10, stop=32.0):
    OUT.mkdir(exist_ok=True, parents=True)
    states, rows = evolve(width, mesh, stop, opening)
    stem = slug(width, mesh, opening)
    np.savez_compressed(
        OUT / (stem + ".npz"), times=list(states), roots=list(states.values())
    )
    (OUT / (stem + ".json")).write_text(
        json.dumps(
            dict(
                width=width,
                mesh=mesh,
                opening=opening,
                stop=stop,
                steps=list(rows.values()),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


@lru_cache(maxsize=32)
def archived(width, mesh=1.0, opening=2**-10):
    name = slug(width, mesh, opening)
    config = json.loads((OUT / (name + ".json")).read_text())
    with np.load(OUT / (name + ".npz"), allow_pickle=False) as z:
        roots = dict(zip(z["times"], z["roots"]))
    return roots, dict(zip(roots, config["steps"]))


def load(n, block, t, mesh=1.0, opening=2**-10):
    """Load the physical numerical root, with all site bonds in input order."""
    return physical_mpo([archived(k, mesh, opening)[0][t] for k in partition(n, block)])


def fidelity(a, b):
    # Squared singular values of sqrt(a) sqrt(b) can lose small scales.
    sa, u = np.linalg.eigh(a)
    sb, v = np.linalg.eigh(b)
    cross = (np.sqrt(np.maximum(0, sa))[:, None] * (u.T @ v)) * np.sqrt(
        np.maximum(0, sb)
    )
    return min(1.0, float(np.linalg.svd(cross, compute_uv=False).sum()))


def one_site(rho, side):
    d = len(rho) // 2
    return (
        np.trace(rho.reshape(d, 2, d, 2), axis1=0, axis2=2)
        if side == "right"
        else np.trace(rho.reshape(2, d, 2, d), axis1=1, axis2=3)
    )


def physical_reduced_pair(t):
    # Two adjacent sites of the vacuum S120 state: their reduced density
    # follows the finite open-interval dephasing including both end channels.
    from ..coherent import spin_interval_xbasis

    return spin_interval_xbasis(2, t)


def cut_lower(widths, blocks, t):
    pair = physical_reduced_pair(t)
    logf = 0.0
    last_end = -3
    count = 0
    last_block = -1
    cut = 0
    marg = {}
    for w, b in blocks.items():
        rho = b @ b
        marg[w] = one_site(rho, "left"), one_site(rho, "right")
    for j, (wa, wb) in enumerate(zip(widths, widths[1:])):
        cut += wa
        if j <= last_block or cut - 1 <= last_end + 1:
            continue
        joint = np.kron(marg[wa][1], marg[wb][0])
        logf += np.log(max(np.finfo(float).tiny, fidelity(pair, joint)))
        count += 1
        last_block = j + 1
        last_end = cut
    # Outward slack for ordinary binary64 local eigensolves.
    return float(np.sqrt(max(0.0, -2 * np.expm1(logf + 2e-13 * count)))), count


def bounds(n, widths, blocks, t):
    from fractions import Fraction
    from ..coherent_long_time.replica import SpinClocks, spectral_moments
    from ..coherent_long_time.moment_root import all_later, identity_lower

    _, cm = spectral_moments(SpinClocks(n, Fraction(str(t))), 4)
    sta_hi = min(2.0, float(all_later(None, cm, 0)))
    sta_lo = float(identity_lower(cm))
    # Avoid cancellation in 1-Tr X/sqrt(d) once each block has relaxed.
    # Normalize the stored block explicitly and compare its entries to identity
    # before combining affinities. Charge the norm drift of the raw product.
    logv = 0.0
    lognorm = 0.0
    for w in widths:
        root = blocks[w].astype(np.longdouble)
        norm = np.sqrt(np.sum(root * root))
        offset = root / norm - np.eye(len(root), dtype=np.longdouble) / np.sqrt(
            np.longdouble(len(root))
        )
        chord = np.sum(offset * offset) / 2
        logv += np.log1p(-chord)
        lognorm += np.log(norm)
    distance = float(np.sqrt(max(0.0, -2 * np.expm1(logv))))
    drift = abs(float(np.expm1(lognorm))) + 5e-13
    lb, cuts = cut_lower(widths, blocks, t)
    upper = min(np.sqrt(2.0) + drift, distance + drift + sta_hi)
    return (
        max(lb - drift, sta_lo - distance - drift, distance - drift - sta_hi, 0.0),
        upper,
        cuts,
    )


def scores(n, block, mesh=1.0, opening=2**-10):
    from .observers import score

    widths = partition(n, block)
    local = {w: archived(w, mesh, opening) for w in set(widths)}
    times = list(next(iter(local.values()))[0])
    for t in times:
        started = perf_counter()
        blocks = {w: pair[0][t] for w, pair in local.items()}
        actual = None
        cuts = 0
        if t == 0:
            lo = hi = actual = 0.0
            method = "exact vacuum"
        elif n <= 10:
            x = physical_mpo([blocks[w] for w in widths])
            sc = score("s120", t, x, basis="x", dense_limit=10)
            lo = hi = actual = sc["signed_actual"]
            method = sc["method"]
            if len(widths) > 1:
                lower, cuts = cut_lower(widths, blocks, t)
                if lower > actual + 1e-10:
                    raise ArithmeticError("cut lower exceeds independent signed score")
        else:
            lo, hi, cuts = bounds(n, widths, blocks, t)
            method = "separated marginal fidelities and stationary moment bounds"
        yield dict(
            n=n,
            block=block,
            block_count=len(widths),
            mesh=mesh,
            opening=opening,
            t=t,
            max_bond=4 ** (max(widths) // 2),
            steps=max(a[1][t]["steps"] for a in local.values()),
            force_stages=max(a[1][t]["stages"] for a in local.values()),
            signed_actual=actual,
            signed_lower=lo,
            signed_upper=hi,
            scorer=method,
            disjoint_cut_pairs=cuts,
            peak_step_negative_retraction=max(
                a[1][t]["negative_correction_max"] for a in local.values()
            ),
            max_block_density_ledger=max(
                a[1][t]["total_scaled_density_defect"] for a in local.values()
            ),
            evolution_seconds=sum(a[1][t]["seconds"] for a in local.values()),
            score_seconds=perf_counter() - started,
        )


def write_rows(path, all_rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)


def aggregate():
    all_rows = []
    for n in SIZES:
        for b in dict.fromkeys([w for w in WIDTHS if w < n] + ([n] if n <= 8 else [])):
            all_rows.extend(scores(n, b))
        print("scored", n, flush=True)
    for mesh, opening in ((0.5, 2**-10), (2.0, 2**-10), (1.0, 2**-12)):
        for n, b in ((4, 4), (6, 6), (8, 4), (32, 4), (128, 4)):
            all_rows.extend(scores(n, b, mesh, opening))
    write_rows(OUT / "block_scaling.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, nargs="+")
    p.add_argument("--mesh", type=float, default=1.0)
    p.add_argument("--opening", type=float, default=2**-10)
    p.add_argument("--stop", type=float, default=32.0)
    p.add_argument("--score", action="store_true")
    a = p.parse_args()
    if a.score:
        aggregate()
    else:
        for b in a.width or range(1, 9):
            produce(b, a.mesh, a.opening, a.stop)
            print("evolved", b, flush=True)
