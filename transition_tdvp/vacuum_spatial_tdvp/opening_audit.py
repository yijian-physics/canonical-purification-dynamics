"""Independent finite-chain audit of why the vacuum requires a separate opening."""

import csv
from pathlib import Path
import numpy as np
from ..coherent import make_fermion, make_s120
from .observers import _dense_root

OUT = Path(__file__).parent / "results" / "opening_audit.csv"


def audit(model, n):
    chain = (make_fermion if model == "pump" else make_s120)(n)
    vacuum = chain.initial_density
    source = chain.rhs(vacuum)
    kernel_source = source[1:, 1:]
    eig = np.linalg.eigvalsh(kernel_source)
    rate = np.trace(kernel_source).real
    rank = int((eig > 1e-10).sum())
    assert rank == (n - 1 if model == "pump" else n)
    assert np.isclose(rate, 2 * (n - 1 if model == "pump" else n))
    unresolved = np.linalg.norm(kernel_source) / np.linalg.norm(source)
    if model == "s120":
        vacuum = np.ones_like(vacuum) / len(vacuum)
    records = []
    for h in (2.0**-16, 2.0**-12, 2.0**-10, 2.0**-8):
        root = _dense_root(model, n, h)
        # Reflect all but the largest (vacuum-continuation) spectral branch.
        # Use eigenvalue tails directly to avoid cancellation in 1-lambda_max.
        w, u = np.linalg.eigh(root)
        wrong = (u * np.r_[-w[:-1], w[-1]]) @ u.conj().T
        records.append(
            dict(
                model=model,
                n=n,
                h=h,
                kernel_source_rank=rank,
                gain_rate=rate,
                minimum_relative_smooth_residual=unresolved,
                distance_to_vacuum=np.linalg.norm(root - vacuum),
                distance_over_sqrt_h=np.linalg.norm(root - vacuum) / np.sqrt(h),
                leading_coefficient=np.sqrt(rate),
                reversed_branch_signed=np.linalg.norm(root - wrong),
                reversed_square_difference=np.linalg.norm(root @ root - wrong @ wrong),
            )
        )
    return records


def main():
    data = [row for m in ("pump", "s120") for n in (2, 4, 6, 8) for row in audit(m, n)]
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


if __name__ == "__main__":
    main()
