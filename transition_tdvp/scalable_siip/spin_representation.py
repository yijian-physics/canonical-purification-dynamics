"""Independent early-time spatial costs using a reduced one-flip reference sector."""

import csv
from math import sqrt
from pathlib import Path
import numpy as np
from factor_tdvp.tangent_solver import tn
from cp_accuracy_refinement import hermitian_round
from ..coherent_long_time import tdvp
from ..vacuum_spatial_tdvp.observers import _spin_sector, _principal


def middle_tail(root, n, cap):
    """Exact nonzero realignment singular values of vacuum plus the single-flip block.

    The one-flip basis here is ordered by physical site. Rows with both flips
    left only have the right vacuum column, and vice versa for both flips right.
    The two remaining rectangular blocks have equal singular values.
    """
    mid = n // 2
    a = root[1:, 1:]
    corner = np.array(
        [
            [root[0, 0], np.linalg.norm(a[mid:, mid:])],
            [np.linalg.norm(a[:mid, :mid]), 0.0],
        ]
    )
    cross = np.linalg.svd(a[:mid, mid:], compute_uv=False)
    spectrum = np.sort(np.r_[np.linalg.svd(corner, compute_uv=False), cross, cross])[
        ::-1
    ]
    return float(np.linalg.norm(spectrum[cap:]))


def sector_compression(n, t, cap):
    words, root, degree, miss = _spin_sector(n, t, n + 1)
    if degree != 1:
        raise ArithmeticError("expected one-flip sector")
    radius = sqrt(2 * miss)
    tail = middle_tail(root, n, cap)
    x = tn.scale(tn.vacuum(n), root[0, 0])
    eig, u = np.linalg.eigh(root[1:, 1:])
    for a, vec in zip(eig[::-1], u.T[::-1]):
        if a <= 0:
            continue
        x = tdvp.cut(tn.add(x, tn.dyad(a * vec, vec)), cap)
    x = hermitian_round(x, cap, normalize=True)
    inside = _principal(x.tensors, words)
    outside = sqrt(max(0.0, tn.norm(x) ** 2 - np.linalg.norm(inside) ** 2))
    distance = np.hypot(np.linalg.norm(inside - root), outside)
    return dict(
        n=n,
        t=t,
        cap=cap,
        sector_dimension=n + 1,
        omitted_probability=miss,
        reference_radius=radius,
        sector_cut_floor=tail,
        physical_cut_lower=max(0.0, tail - radius),
        constructed_bond=x.bond_dimension(),
        feasible_upper=distance + radius + sqrt(np.finfo(float).eps),
    )


def main():
    out = Path(__file__).with_name("results") / "spin"
    out.mkdir(exist_ok=True, parents=True)
    rows = [
        sector_compression(n, t, 5)
        for n in (8, 16, 32, 64, 96)
        for t in (2**-20, 2**-16)
    ]
    with (out / "representation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
