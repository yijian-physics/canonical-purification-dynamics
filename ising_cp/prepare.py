"""Build and check clean open-chain Ising MPS inputs for the SIIP experiments.

Run from this directory with "python prepare.py --sizes 32 64" for a short
run, or "python prepare.py --high-input" for every reference checkpoint.
The default output directory is solver/ next to this script. Existing files
are checked and reused. Use a fresh --out directory to rebuild from scratch.

The recorded hashes compare complete NPZ files on the reference platform.
Different SVD vector signs, BLAS kernels or ZIP formats may change them.
The physical checks run even when the hash matches.
"""

import argparse
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

# Use one thread per kernel, as in the reference runs.
if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from solver.fastgs import build

DEFAULT_BONDS = {16: 14, 32: 16, 64: 18, 128: 22, 256: 26}
# Excess energy above the exact ground state, and SHA-256 of each clean MPS.
REFERENCES = {
    (16, 14): (9.4857e-13, "a4e2759e50c942256b5d56d4f0967dc33cfc702b1a005a9d7f280a29c4164b25"),
    (32, 16): (1.9332e-10, "d47ec10a2f8ab43473825d42bc0226d6302464fc7995be273cc764792930832e"),
    (64, 18): (7.7911e-9, "99b2034b76d8310e2b946f828f0a0f5b013f3564d334777a659798dcd5a5d1fc"),
    (128, 22): (2.7130e-8, "628f4877a5eef34b0fe084d002db600c90ff985499e0799fb723fdbbfd7c9f0c"),
    (256, 26): (1.3125e-7, "c13e73fa9594595a0eec0e9b3cb425cf7078738c4e9e88c9968c9befb2975dbe"),
    (256, 36): (4.2282e-9, "09d593d899928ea801e3ed882c6415500d74a7a9cc9ddacb80ad183c8b095a33"),
}


def validate(path, n, bond, strict=False):
    """Recontract norm, parity and energy independently of the DMRG gauge."""
    target, digest = REFERENCES[n, bond]
    norm = parity = np.ones((1, 1))
    h = previous_x = np.zeros((1, 1))
    with np.load(path, allow_pickle=False) as data:
        if len(data.files) != n + 1:
            raise ValueError(f"Wrong length in {path}")
        for j in range(n):
            a = data[f"arr_{j}"]
            if (
                a.ndim != 3
                or a.shape[:2] != (len(norm), 2)
                or not 1 <= a.shape[2] <= bond
                or not np.isrealobj(a)
            ):
                raise ValueError(f"Unexpected tensor at site {j} in {path}")
            u, v = a[:, 0], a[:, 1]
            # H_j = H_(j-1) - Z_j - X_(j-1) X_j, with an open left end.
            h = (
                u.T @ (h - norm) @ u
                + v.T @ (h + norm) @ v
                - u.T @ previous_x @ v
                - v.T @ previous_x @ u
            )
            previous_x = u.T @ norm @ v + v.T @ norm @ u
            parity = u.T @ parity @ u - v.T @ parity @ v
            norm = u.T @ norm @ u + v.T @ norm @ v
        recorded = float(data["e"])

    if norm.shape != (1, 1) or not np.allclose(
        [norm.item(), parity.item()], 1.0, atol=1e-10, rtol=0
    ):
        raise ValueError(f"Expected normalized even MPS in {path}")
    # Singular values of the bidiagonal open-chain Majorana matrix.
    e0 = -2 * np.sin((2 * np.arange(n) + 1) * np.pi / (4 * n + 2)).sum()
    error = h.item() / norm.item() - e0
    if not np.isclose(error, recorded, atol=1e-10, rtol=0) or not np.isclose(
        error, target, atol=1e-10, rtol=0.05
    ):
        raise ValueError(f"Unexpected energy error in {path}: {error} vs {target}")
    match = sha256(path.read_bytes()).hexdigest() == digest
    print(f"{path.name}  E-E0={error:.6g}  archive hash {'matches' if match else 'differs'}")
    if strict and not match:
        raise ValueError(f"Reference file hash mismatch in {path}")


def prepare(out, n, bond, strict=False):
    """Publish each checkpoint only after validation succeeds."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"cpcheck_{n}_{bond}.npz"
    if path.exists():
        validate(path, n, bond, strict)
    else:
        with TemporaryDirectory(dir=out) as staging:
            staged = Path(staging) / path.name
            tensors, error = build(n, bond)
            np.savez(staged, *tensors, e=error)
            validate(staged, n, bond, strict)
            staged.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", nargs="+", type=int, choices=tuple(DEFAULT_BONDS), default=list(DEFAULT_BONDS)
    )
    parser.add_argument(
        "--high-input",
        action="store_true",
        help="also generate the N=256, D=36 input convergence control",
    )
    parser.add_argument(
        "--strict", action="store_true", help="require byte-identical reference checkpoints"
    )
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "solver")
    args = parser.parse_args()
    for n in args.sizes:
        prepare(args.out, n, DEFAULT_BONDS[n], args.strict)
    if args.high_input:
        prepare(args.out, 256, 36, args.strict)


if __name__ == "__main__":
    main()
