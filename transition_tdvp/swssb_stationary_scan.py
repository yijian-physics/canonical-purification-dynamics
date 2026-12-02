"""Compute static finite-size controls for the SWSSB TDVP trajectories."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .swssb import ABSORB, SCRAMBLE, stationary_populations, swssb_observables


def stationarity_residual(p, n, alpha):
    """Check the expanded state with direct local updates in the full chain."""
    tensor = p.reshape((2,) * n)
    residual = -n * tensor
    for j in range(n):
        pair = [(j - 1) % n, j]
        for sites, channel, rate in ((pair, ABSORB, 1-alpha),
                                     (pair + [(j+1) % n], SCRAMBLE, alpha)):
            order = sites + [k for k in range(n) if k not in sites]
            blocks = tensor.transpose(order).reshape(2**len(sites), -1)
            update = (channel @ blocks).reshape(tensor.shape).transpose(np.argsort(order))
            residual += rate * update
    return float(np.linalg.norm(residual.ravel(), 1))


def stationary_row(n, alpha):
    p = stationary_populations(n, alpha)
    obs = swssb_observables(p, n)
    # Local map |s> -> |s,s> is isometric and leaves spatial Schmidt values
    # invariant. A central-cut tail bounds the L2 error of any bond-chi CP MPS.
    cut = n // 2
    schmidt = np.linalg.svd(np.sqrt(p).reshape(2**cut, -1), compute_uv=False)
    row = dict(n=n, alpha=alpha, stationarity_residual_l1=stationarity_residual(p, n, alpha),
               defect_density=obs["defect_density"],
               antipodal_fidelity=obs["fidelity"], cmi_nats_by_radius=json.dumps(obs["cmi"]))
    for chi in (2, 4, 8, 16):
        row[f"root_error_lower_bound_chi{chi}"] = np.linalg.norm(schmidt[chi:])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 6, 8, 10, 12, 14, 16])
    parser.add_argument("--alpha", type=float, nargs="+",
                        default=[0., .15, .30, .38, .44, .50, .60, .80, 1.])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = None
        for n in args.sizes:
            for alpha in args.alpha:
                row = stationary_row(n, alpha)
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
