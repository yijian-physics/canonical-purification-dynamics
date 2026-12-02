"""Offline resolved-force audit on the six-site positive S120 opening."""

from pathlib import Path
from time import perf_counter
import csv
import numpy as np
from factor_tdvp.tangent_solver import matrix
from ..coherent_long_time import tdvp
from ..vacuum_spatial_tdvp.spin_native import native_open
from .forces import solve_force


def run():
    data = []
    for order in (4, 6):
        n = 6
        x, _ = native_open(n, 1 / 1024, order, 64)
        rhs = tdvp.generator(tdvp.multiply(x, x))
        a = matrix(x)
        b = matrix(rhs)
        w, u = np.linalg.eigh((a + a.conj().T) / 2)
        den = w[:, None] + w[None, :]
        g = u.conj().T @ b @ u
        resolved = np.divide(g, den, out=np.zeros_like(g), where=den > 1e-12)
        exact = u @ resolved @ u.conj().T
        for arm in ("S-PCG", "S-II-P"):
            for it, metric in (
                (32, "identity"),
                (32, "product"),
                (96, "product"),
                (200, "product"),
                (48, "pair"),
                (16, "local-spectrum"),
                (32, "local-spectrum"),
            ):
                tick = perf_counter()
                f, c = solve_force(
                    x,
                    rhs,
                    arm,
                    work=64,
                    force_cap=64,
                    maxiter=it,
                    rtol=1e-10,
                    metric=metric,
                    range_check="spectrum",
                    chart="split",
                    shift=1e-10,
                )
                d = matrix(f)
                data.append(
                    dict(
                        order=order,
                        arm=arm,
                        budget=it,
                        metric=metric,
                        min_eigenvalue=w[0],
                        unresolved=float(np.linalg.norm(g[den <= 1e-12])),
                        exact_norm=np.linalg.norm(exact),
                        relative_velocity=np.linalg.norm(d - exact)
                        / np.linalg.norm(exact),
                        projected_residual=c["projected_residual"]
                        / c["projected_source_norm"],
                        solver=c["method"],
                        seconds=perf_counter() - tick,
                    )
                )
    p = Path(__file__).with_name("results") / "spin" / "opening_forces.csv"
    with p.open("w", newline="") as f:
        rows = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        rows.writeheader()
        rows.writerows(data)


if __name__ == "__main__":
    run()
