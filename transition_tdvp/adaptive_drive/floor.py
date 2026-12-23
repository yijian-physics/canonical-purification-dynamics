"""Offline local-unitary optimum for the second and third bath maps.

Run after regenerating reference roots, using the same DRIVE_WORK directory.
    python3 -m transition_tdvp.adaptive_drive.floor
    python3 -m unittest transition_tdvp.adaptive_drive.test_floor

Writing the paired purification as a matrix X with the window on its rows,
min_U ||UX - Y||_F is a unitary Procrustes problem. Reduced QR factors give
X = Qx Rx, Y = Qy Ry. The nonzero singular values of Y X† equal those of
Ry Rx†. An optimal U sends Qx into Qy with the polar factor of Ry Rx†.
Computing the residual directly in these smaller coordinates also works when
the optimum is nearly zero. A gate on a smaller subwindow embeds into a
six-site gate via identities, so the minimum over every covering six-site
window bounds *any* contiguous window of width at most six on this map.

For a stored pre-map state with error e, unitarity gives a post-map error
of at least floor - e - delta, where delta is the norm of the subsequent
split/renormalization displacement. The CSV includes the minimum displacement
needed to allow both adjacent grades below 1%, after a numerical allowance.
Nothing computed here is supplied to a solver.
"""

import csv

import numpy as np

from ..multilayer_scaling.driven import ROOT_RADIUS
from ..noncommuting_drive.grade import principal
from ..noncommuting_drive.protocol import N, THREADS
from ..noncommuting_drive.reference import path
from .design import CASES, DATA, read

WIDTH = 6
GOAL = 0.01
# 1-Lipschitz in each root. Include a conservative empirical allowance
# for the QR/SVD evaluation on unit-norm inputs.
RADIUS = 2 * ROOT_RADIUS + 1e-9
FILE = DATA / "floors.csv"


def unfold(a, left, width):
    """Move both physical and auxiliary axes of each window site to the front."""
    n = len(a).bit_length() - 1
    assert a.shape == (2**n, 2**n) and 0 <= left <= n - width
    order = [*range(left, left + width), *range(left), *range(left + width, n)]
    axes = [x for j in order for x in (j, n + j)]
    return a.reshape((2,) * (2 * n)).transpose(axes).reshape(4**width, -1)


def optimum(x, y):
    """Return the direct residual, maximal real overlap, and squared-distance check."""
    assert x.shape == y.shape
    a, b = (np.linalg.qr(q, mode="r") for q in (x, y))
    u, s, vh = np.linalg.svd(b @ a.conj().T, full_matrices=False)
    distance = float(np.linalg.norm((u @ vh) @ a - b))
    overlap = float(s.sum())
    via_trace = float(np.vdot(x, x).real + np.vdot(y, y).real - 2 * overlap)
    return distance, overlap, abs(distance**2 - via_trace)


def starts(j):
    return range(max(0, j + 3 - WIDTH), min(j, N - WIDTH) + 1)


def rows():
    for case in CASES:
        ref = read(path(case))["rows"]
        for i in (2, 3):
            before, after = ref[i - 2 : i]
            j = after["j"]
            assert after["op"] == "bath" and after["event"] == i and j == 2 * (i - 1)
            x, y = principal(case, i - 1), principal(case, i)
            for left in starts(j):
                d, overlap, gap = optimum(unfold(x, left, WIDTH), unfold(y, left, WIDTH))
                lo = max(0.0, d - RADIUS)
                assert gap < 1e-10
                print(case, i, left, d, flush=True)
                yield dict(
                    case=case,
                    event=i,
                    j=j,
                    left=left,
                    width=WIDTH,
                    floor=d,
                    lower=lo,
                    upper=d + RADIUS,
                    min_displacement=max(0.0, lo - 2 * GOAL),
                    overlap=overlap,
                    sq_identity_gap=gap,
                    before_sha256=before["root_sha256"],
                    after_sha256=after["root_sha256"],
                )
            del x, y


def build():
    import os

    assert all(os.environ[k] == "1" for k in THREADS)
    records = list(rows())
    with FILE.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    build()
