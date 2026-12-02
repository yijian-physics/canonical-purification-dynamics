"""Independent signed-root bound using an exact density residual and a positive comparator."""

from math import comb
from pathlib import Path
import argparse
import json

import numpy as np
from factor_tdvp.tangent_solver import mpo, tn
from ..coherent_long_time import tdvp
from ..coherent_long_time.spin import physical_basis
from ..offcritical_siip.spin import channel, conditional_factor


def row_bound(residual):
    """Nuclear-norm bound via row Frobenius norms grouped by excitation count."""
    # Orthogonalize the residual before accumulating its squared masses to
    # avoid cancellation between the positive and negative direct-sum branches.
    residual = tn.compress(residual, residual.bond_dimension(), tolerance=0.0)[0]
    cores = physical_basis(residual.tensors)
    groups = np.ones((1, 1, 1))
    for core in cores:
        masses = np.zeros((len(groups) + 1, core.shape[-1], core.shape[-1]), complex)
        for p in range(4):
            a = core[:, p, :]
            masses[p // 2 : p // 2 + len(groups)] += a.conj().T @ groups @ a
        groups = masses
    squared = groups[:, 0, 0].real
    return sum(
        np.sqrt(comb(len(cores), k) * max(0.0, v)) for k, v in enumerate(squared)
    )


def bound(x, t, gamma, window=5, factor_bond=10):
    # X and the reference density are represented in the jump eigenbasis.
    # rho is evaluated from the input only at this checkpoint.
    rho = channel(tdvp.initial(x.n), t, gamma)
    residual = tn.add(tdvp.multiply(x, x), rho, beta=-1.0)
    density_trace_upper = row_bound(residual)
    H = conditional_factor(x.n, t, window, factor_bond, gamma)
    G = tdvp.multiply(H, mpo.adjoint(H))
    G = tn.scale(G, 1 / tn.norm(G))
    distance = float(tn.distance(x, G))
    return dict(
        upper=min(2.0, 2 * distance + np.sqrt(density_trace_upper)),
        negative_upper=distance,
        density_trace_upper=density_trace_upper,
        window=window,
        factor_bond=factor_bond,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--factor-bond", type=int, default=10)
    args = parser.parse_args()
    with np.load(args.snapshot) as data:
        cores = [data[f"core{i}"] for i in range(len(data.files) - 1)]
        x = tn.MPS(len(cores), max_bond=1)
        x.tensors, x.center = cores, len(cores) - 1
        t = float(data["t"])
    print(json.dumps(bound(x, t, args.gamma, args.window, args.factor_bond)))
