"""Offline finite-size relaxation diagnostics in two odd-parity sectors of the ring."""

import csv

import numpy as np
from scipy.sparse.linalg import eigs

from ..spcg_galerkin_scaling.ring_reference import model_source
from ..swssb import swssb_generator
from .ring_study import CRITICAL, OUT, RATES


def gap(generator):
    n = generator.shape[0]
    if n <= 100:
        values, vectors = np.linalg.eig(generator.toarray())
    else:
        rng = np.random.default_rng(873102)
        values, vectors = eigs(
            generator, k=7, ncv=32, which="LR", tol=1e-11, v0=rng.normal(size=n)
        )
    order = np.argsort(values.real)[::-1]
    a, b = order[:2]
    if abs(values[a]) > 1e-8 or values[b].real >= 0:
        raise ArithmeticError(("unresolved stationary root", values[order]))
    residual = float(
        np.linalg.norm(generator @ vectors[:, b] - values[b] * vectors[:, b])
        / np.linalg.norm(vectors[:, b])
    )
    if residual > 1e-8:
        raise ArithmeticError(("unresolved gap", residual))
    return {
        "dimension": n,
        "slow_real": float(values[b].real),
        "slow_imag": float(values[b].imag),
        "gap": float(-values[b].real),
        "residual": residual,
    }


def main():
    rows = []
    for n in (6, 8, 10, 12, 14, 16):
        for a in (*RATES, CRITICAL):
            invariant, _, _ = model_source(n, a, "uniform")
            rows.append(
                dict(n=n, alpha=a, sector="translation-invariant odd", **gap(invariant))
            )
            if n <= 12:
                word = np.array([k for k in range(2**n) if bin(k).count("1") % 2 == 1])
                full = swssb_generator(n, a)[word][:, word]
                rows.append(dict(n=n, alpha=a, sector="all odd", **gap(full)))
    with (OUT / "ring_gaps.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
