"""Offline root, sign, dark-orbital and checkpoint audits for saved pump MPOs."""

import csv
import hashlib
import json

import numpy as np
from factor_tdvp.tangent_solver import matrix, mpo, tn

from .observers import _dense_root, score
from .pump_runs import OUT
from .pump_spatial import moments_sweep


def load(path, index):
    with np.load(path, allow_pickle=False) as saved:
        n = sum(k.startswith(f"x{index}_") for k in saved.files)
        if not n:
            raise ValueError("unknown archive index")
        x = tn.MPS(n, max_bond=1)
        x.tensors = [saved[f"x{index}_{j}"] for j in range(n)]
    x.center = n - 1
    x.max_bond = x.bond_dimension()
    return x


def audit():
    rows = []
    for path in sorted(OUT.glob("n*.npz")):
        source = path.with_suffix(".json")
        logs = json.loads(source.read_text())
        with np.load(path, allow_pickle=False) as saved:
            indices = saved["indices"].tolist()
            times = saved["times"].tolist()
        for j, t in zip(indices, times):
            x = load(path, j)
            event = logs["events"][j]
            if t != event["t"]:
                raise ValueError("archive clock mismatch")
            c, _ = moments_sweep(x)
            dark = (-1.0) ** np.arange(x.n) / np.sqrt(x.n)
            weight = float(dark @ c @ dark)
            norm = tn.norm(x)
            anti = tn.distance(x, mpo.adjoint(x)) * 0.5
            neg = least = absolute_error = squared_error = None
            if x.n <= 8:
                a = matrix(x)
                eig, vectors = np.linalg.eigh((a + a.conj().T) / 2)
                ref = _dense_root("pump", x.n, t)
                absolute = (vectors * np.abs(eig)) @ vectors.conj().T
                absolute_error = float(np.linalg.norm(absolute - ref))
                squared_error = float(np.linalg.norm(a @ a - ref @ ref))
                neg = float(np.linalg.norm(np.minimum(0, eig)))
                least = float(eig[0])
            if abs(norm - 1) > 1e-9 or anti > 1e-9:
                raise ValueError("normalized Hermitian archive check failed")
            if x.n <= 8:
                compare = score("pump", t, x)
                if abs(event["signed_upper"] - compare["signed_upper"]) > 1e-9:
                    raise ValueError("signed root replay mismatch")
            rows.append(
                {
                    "file": path.name,
                    "index": j,
                    "t": t,
                    "n": x.n,
                    "chi": x.bond_dimension(),
                    "norm": norm,
                    "antihermitian": anti,
                    "dark_occupation": weight,
                    "negative_part": neg,
                    "absolute_root_error": absolute_error,
                    "squared_density_error": squared_error,
                    "least_eigenvalue": least,
                    "signed_lower": event["signed_lower"],
                    "signed_upper": event["signed_upper"],
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    with (OUT / "archive_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    rows = audit()
    print(f"Checked {len(rows)} archived physical roots.")
