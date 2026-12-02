"""Finite-window positive comparators for two saved S120 states, with dense calibration."""

import json
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import matrix, mpo, tn
from ..offcritical_siip.spin import local_channel
from ..offcritical_siip.spin_score import dense_blocks
from ..scalable_siip.spin_open import power, split
from .spin_study import OUT


def comparator(n, t, width, cap):
    # Extend the offcritical spin conditional factor to larger observer windows.
    root4 = power(local_channel(width, t, 1.0), 0.25, 1e-15)
    inverse = power(local_channel(width - 1, t, 1.0), -0.25, 1e-15)
    cond = np.kron(inverse, np.eye(2)) @ root4
    cores = split(tn.to_interleaved(root4, width).reshape(1, -1), width, cap)
    perm = [0, *range(1, 2 * width + 1, 2), *range(2, 2 * width + 1, 2)]
    rev = np.argsort(perm)
    d = 2**width
    for _ in range(width, n):
        first = len(cores) - width + 1
        block = cores[first]
        for core in cores[first + 1 :]:
            block = np.tensordot(block, core, axes=(-1, 0))
        dims = [len(block), *([2] * (2 * width))]
        block = (block * np.eye(2).ravel()).reshape(dims).transpose(perm)
        appended = block.reshape(-1, d, d) @ cond
        cores[first:] = split(appended.reshape(dims).transpose(rev), width, cap)
    factor = tn.MPS(n, max_bond=cap)
    factor.tensors, factor.center = cores, n - 1
    approx = mpo.multiply(factor, mpo.adjoint(factor))
    return tn.scale(approx, 1 / tn.norm(approx))


def run():
    rows = []
    for tag in ("general_n16", "window_n16"):
        with np.load(OUT / (tag + "_worst.npz")) as f:
            x = tn.MPS(16, max_bond=6)
            x.tensors, x.center = [f[f"core{j}"] for j in range(16)], 15
            t = float(f["t"])
        exact = dense_blocks(10, t, 1.0)
        previous = None
        for width, cap in ((5, 10), (6, 10), (7, 10), (8, 10), (8, 16), (9, 12)):
            tick = perf_counter()
            approx = comparator(16, t, width, cap)
            small = comparator(10, t, width, cap)
            calibration = float(np.linalg.norm(matrix(small) - exact))
            z = dict(
                case=tag,
                t=t,
                width=width,
                factor_bond=cap,
                n16_estimated_signed_error=float(tn.distance(approx, x)),
                n10_reference_error=calibration,
                n16_change_from_preceding=(
                    float(tn.distance(previous, approx)) if previous else None
                ),
                seconds=perf_counter() - tick,
            )
            previous = approx
            rows.append(z)
            (OUT / "window_reference.json").write_text(
                json.dumps(rows, indent=2) + "\n"
            )
            print(z, flush=True)
    return rows


def check_bounds(width, factor_bond, work_bond, filename):
    from ..offcritical_siip.spin import channel
    from ..coherent_long_time import tdvp
    from ..pump_scaling.kernels import round_root
    from .spin_bound import row_bound

    rows = []
    for tag in ("window_n16", "general_n16"):
        with np.load(OUT / (tag + "_worst.npz")) as data:
            x = tn.MPS(16, max_bond=6)
            x.tensors = [data[f"core{j}"] for j in range(16)]
            x.center, t = 15, float(data["t"])
        start = perf_counter()
        g = comparator(16, t, width, factor_bond)
        q, cut = round_root(g, work_bond)
        rho = channel(tdvp.initial(16), t, 1.0)
        residual = row_bound(tn.add(tdvp.multiply(q, q), rho, beta=-1.0))
        distance = tn.distance(x, g)
        # G and Q have unit Frobenius norm, so ||G²-Q²||_1 <= 2 ||G-Q||_F.
        upper = distance + np.sqrt(2 * cut + residual)
        rows.append(
            dict(
                case=tag,
                t=t,
                width=width,
                factor_bond=factor_bond,
                root_work_bond=work_bond,
                distance=distance,
                cut=cut,
                density_trace_upper=residual,
                signed_upper=upper,
                seconds=perf_counter() - start,
            )
        )
    (OUT / filename).write_text(json.dumps(rows, indent=2) + "\n")
    return rows


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bounds", action="store_true")
    if p.parse_args().bounds:
        check_bounds(8, 16, 16, "window_reference_bounds.json")
        check_bounds(9, 18, 16, "window_reference_refined.json")
    else:
        run()
