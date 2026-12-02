"""Offline sign and signed-root diagnostics of the pump at one diffusion time.

Restrict the stored Hermitian physical X to mutually orthogonal fixed-number
sectors. Their negative-part Frobenius norms in quadrature lower-bound that of
X, by pinching and distance to the PSD cone. The one- and two-hole blocks also
contain the two largest exact root eigenvectors at t=N².
"""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from factor_tdvp.tangent_solver import matrix, tn
from ..coherent import make_fermion
from ..coherent_long_time.pump import basis_rows, rates
from ..root_only_certified.coherent_algebra import dark_creation
from .branch_audit import read_roots
from .observers import _principal

BASE = Path(__file__).parent / "results"


def fixed_holes(n, holes):
    patterns = list(combinations(range(n), holes))
    words = np.ones((len(patterns), n), dtype=np.intp)
    for row, empty in enumerate(patterns):
        words[row, list(empty)] = 0
    return patterns, words


def negative_norm(array):
    eig = np.linalg.eigvalsh((array + array.T.conj()) / 2)
    return float(np.linalg.norm(np.minimum(eig, 0.0)))


def diagnose(path):
    time, root = list(read_roots(path))[-1]
    n = root.n
    if time != n * n:
        raise ValueError(f"{path.name} has no terminal diffusion-time root")
    local = []
    words = []
    for holes in (0, 1, 2):
        patterns, physical = fixed_holes(n, holes)
        local.append(_principal(root.tensors, physical))
        words.append(physical)

    # The physical Fock basis uses the Jordan-Wigner prefix on occupied sites.
    # Removing the alternating dark orbital cancels that prefix in every term.
    modes = basis_rows(n, np.arange(n))
    d0, d1 = modes[:, 0], modes[:, 1]
    filled_bright = (-1.0) ** np.arange(n) * d0
    one_bright_hole = np.array(
        [(-1.0) ** (i + j) * (d0[j] * d1[i] - d0[i] * d1[j]) for i, j in patterns]
    )
    for ket in (filled_bright, one_bright_hole):
        np.testing.assert_allclose(ket @ ket, 1.0, atol=1e-13)
    measured = float(np.vdot(filled_bright, local[1] @ filled_bright).real)
    measured_hole = float(np.vdot(one_bright_hole, local[2] @ one_bright_hole).real)
    eigenrates = rates(n)[1:]
    log_filled_rest = np.log1p(-np.exp(-time * eigenrates[1:])).sum()
    rest = np.exp(0.5 * log_filled_rest)
    exact = rest * np.sqrt(-np.expm1(-time * eigenrates[0]))
    exact_hole = rest * np.exp(-0.5 * time * eigenrates[0])
    # Other orthogonal eigendirections carry this Frobenius norm in total.
    tail = np.sqrt(-np.expm1(log_filled_rest))
    sq = (
        tn.norm(root) ** 2
        + rest**2
        - 2 * (measured * exact + measured_hole * exact_hole)
    )
    distance = np.sqrt(max(0.0, sq))
    neg = [negative_norm(block) for block in local]
    row = dict(
        n=n,
        t=time,
        archive=path.name,
        negative_filled=neg[0],
        negative_one_hole=neg[1],
        negative_two_holes=neg[2],
        negative_part_lower=float(np.linalg.norm(neg)),
        bright_filled_expectation=measured,
        bright_filled_exact=exact,
        dark_and_slowest_holes_expectation=measured_hole,
        dark_and_slowest_holes_exact=exact_hole,
        other_root_fro=tail,
        signed_lower=max(0.0, distance - tail),
        signed_upper=distance + tail,
        dense_negative=None,
        dense_signed=None,
    )
    if n == 8:
        mat = matrix(root)
        true = make_fermion(n).reference_root(time)
        codes = [w @ (1 << np.arange(n - 1, -1, -1)) for w in words]
        for a, inds in zip(local, codes):
            np.testing.assert_allclose(a, mat[np.ix_(inds, inds)], atol=2e-13)
        ket = matrix(dark_creation(n)).conj().T[:, -1]
        np.testing.assert_allclose(ket[codes[1]], filled_bright, atol=2e-13)
        np.testing.assert_allclose(ket.conj() @ true @ ket, exact, atol=2e-13)
        np.testing.assert_allclose(
            one_bright_hole @ true[np.ix_(codes[2], codes[2])] @ one_bright_hole,
            exact_hole,
            atol=2e-13,
        )
        row["dense_signed"] = np.linalg.norm(mat - true)
        row["dense_negative"] = negative_norm(mat)
        assert row["negative_part_lower"] <= row["dense_negative"] + 2e-13
        assert (
            row["signed_lower"] - 2e-12
            <= row["dense_signed"]
            <= row["signed_upper"] + 2e-12
        )
    return row


def main(sizes):
    rows = []
    for n in sizes:
        tag = f"n{n}_chi8_k2_ds0.18_open0.001_t{n * n}_exact_trust0.1_dark_stream.npz"
        rows.append(diagnose(BASE / "pump" / tag))
    with (BASE / "pump_terminal.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(
            r["n"],
            r["negative_part_lower"],
            r["bright_filled_expectation"],
            r["signed_lower"],
            r["signed_upper"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", type=int, nargs="+", default=[8, 16, 24, 32])
    main(p.parse_args().sizes)
