"""Compare old and corrected current-root pair lifts on independent states."""

import csv
import json
from pathlib import Path

import numpy as np

from factor_tdvp.tangent_solver import matrix, tn
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action

from ..offcritical_siip.pump import current_coefficient, projected_rhs
from ..offcritical_siip.pump_test import dense_rhs
from ..projected import _COORDS
from ..scalable_siip.pump import gaussian_train
from ..vacuum_spatial_tdvp.pump_spatial import (
    bright,
    gain,
    moments_sweep,
    pair_action,
    pair_ops,
)
from .kernels import make_space, sylvester_action
from .numerics import coefficient_gaussian, coefficient_hybrid

OUT = Path(__file__).parent / "results"


def diagnostic(x, gamma, kind, time=None):
    covariance, cross = moments_sweep(x)
    gram = gain(x.n) + gamma * np.eye(x.n)
    basis = bright(x.n) if gamma == 0 else np.eye(x.n)
    values, modes = np.linalg.eigh(basis.T @ ((covariance + covariance.T) / 2) @ basis)
    u = basis @ modes
    gaussian_cross = (
        u * np.sqrt(np.clip(values, 0, 1) * np.clip(1 - values, 0, 1))
    ) @ u.T
    source = gram - (gram @ covariance + covariance @ gram) / 2
    old = current_coefficient(x, gamma)
    space = make_space(x)
    b = projected_rhs(x, space, gamma)
    action = sylvester_action(space, x)
    rows = []
    for method in ("legacy", "gaussian", "measured", "hybrid"):
        try:
            k = (
                old
                if method == "legacy"
                else coefficient_hybrid(x, gamma)[0]
                if method == "hybrid"
                else coefficient_gaussian(x, gamma, measured=method == "measured")[0]
            )
        except ArithmeticError as exc:
            rows.append(
                {
                    "kind": kind,
                    "n": x.n,
                    "gamma": gamma,
                    "t": time,
                    "predictor": method,
                    "issue": str(exc),
                }
            )
            continue
        rails = [
            np.einsum("ps,lsir->lpir", _COORDS.conj(), o, optimize=True)
            for o in pair_ops(x.n, k)
        ]
        v = encode_action(space.frame, rails, x).real
        radial = space.encode(x)
        v -= (v @ radial) * radial
        row = {
            "kind": kind,
            "n": x.n,
            "gamma": gamma,
            "t": time,
            "predictor": method,
            "commutator_norm": float(
                np.linalg.norm(gram @ covariance - covariance @ gram)
            ),
            "cross_gaussian_defect": float(np.linalg.norm(cross - gaussian_cross)),
            "covariance_velocity_defect": float(
                np.linalg.norm(cross @ k + k @ cross - source)
            ),
            "projected_sylvester_relative": float(
                np.linalg.norm(action(v) - b) / np.linalg.norm(b)
            ),
            "coefficient_change": float(np.linalg.norm(k - old) / np.linalg.norm(old)),
            "issue": None,
        }
        if x.n <= 4:
            X, F = matrix(x), matrix(pair_action(x, k))
            rhs = dense_rhs(x.n, gamma, X @ X)
            row["ambient_sylvester_relative"] = float(
                np.linalg.norm(X @ F + F @ X - rhs) / np.linalg.norm(rhs)
            )
        rows.append(row)
    return rows


def late_failure():
    """Small dense diagnostics of archived trial roots; never evolution input."""
    rows = []
    for tag in (
        "new_gaussian_n8_g1_t1.0",
        "new_gaussian_n8_g1_terminal",
        "new_measured_n8_g1_t1.0",
        "new_measured_n8_g1_terminal",
        "num_predict_n8_g1_terminal",
        "new_hybrid_n8_g1_terminal",
    ):
        path = OUT / (tag + ".npz")
        if not path.exists():
            continue
        z = np.load(path)
        x = tn.MPS(8, max_bond=16)
        x.tensors = [z[f"core{i}"] for i in range(8)]
        x.center = 7
        c, s = moments_sweep(x)
        n, u = np.linalg.eigh(c)
        sc = (u * np.sqrt(np.maximum(0, n * (1 - n)))) @ u.T
        g = gain(8) + np.eye(8)
        X = matrix(x)
        xe = np.linalg.eigvalsh(X)
        row = {
            "tag": tag,
            "t": float(z["t"]),
            "cov_min": float(n[0]),
            "cov_max": float(n[-1]),
            "cross_min": float(np.linalg.eigvalsh(s)[0]),
            "cross_gaussian_defect": float(np.linalg.norm(s - sc)),
            "negative_root_norm": float(np.linalg.norm(xe[xe < 0])),
            "commutator": float(np.linalg.norm(c @ g - g @ c)),
        }
        for kind in ("legacy", "gaussian", "measured", "hybrid"):
            try:
                k = (
                    current_coefficient(x, 1.0)
                    if kind == "legacy"
                    else coefficient_hybrid(x, 1.0)[0]
                    if kind == "hybrid"
                    else coefficient_gaussian(x, 1.0, kind == "measured")[0]
                )
            except ArithmeticError as exc:
                row[kind] = str(exc)
                continue
            f = matrix(pair_action(x, k))
            row[kind] = {
                "knorm": float(np.linalg.norm(k)),
                "fnorm": float(np.linalg.norm(f)),
                "cov_defect": float(
                    np.linalg.norm(s @ k + k @ s - (g - (g @ c + c @ g) / 2))
                ),
                "root_radial": float(np.vdot(X, f).real),
            }
        rows.append(row)
    (OUT / "gaussian_late_failure.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def main():
    rows = []
    for n in (3, 4):
        for gamma in (0.0, 1.0):
            rng = np.random.default_rng(192 + n)
            basis = bright(n) if gamma == 0 else np.eye(n)
            m = basis.shape[1]
            modes = basis @ np.linalg.qr(rng.normal(size=(m, m)))[0]
            occupancy = np.linspace(0.12, 0.83, m)
            if gamma == 0:
                modes = np.column_stack((modes, (-1.0) ** np.arange(n) / np.sqrt(n)))
                occupancy = np.r_[occupancy, 0.0]
            x, _ = gaussian_train(modes, np.sqrt(occupancy), np.sqrt(1 - occupancy), 64)
            rows += diagnostic(x, gamma, "random noncommuting Gaussian")
    archive = Path(__file__).parent.parent / "unified_siip/results"
    for n in (8, 12):
        for gamma in (0.0, 1.0):
            packed = np.load(archive / f"pump_lean_a0.001_n{n}_g{int(gamma)}.npz")
            index = int(np.flatnonzero(packed["times"] == 0.125)[0])
            x = tn.MPS(n, max_bond=16)
            x.tensors = [packed[f"x{index}_{j}"] for j in range(n)]
            x.center = n - 1
            rows += diagnostic(x, gamma, "stored numerical root", 0.125)
    OUT.mkdir(exist_ok=True)
    (OUT / "gaussian_lift_diagnostics.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )
    with (OUT / "gaussian_lift_diagnostics.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r, flush=True)
    late_failure()


if __name__ == "__main__":
    main()
