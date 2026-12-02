"""Independent sign and invariant-support diagnostics on selected saved spatial roots."""

import csv
import gzip
import json
from pathlib import Path
import numpy as np
from factor_tdvp.tangent_solver import matrix, mpo, tn
from ..root_only_certified.coherent_algebra import dark_creation, multiply

RESULTS = Path(__file__).parent / "results"


def read_roots(path):
    with np.load(path, allow_pickle=False) as store:
        if "indices" in store:
            ids = store["indices"]
            prefix = "x"
            n = json.loads(path.with_suffix(".json").read_text())["case"]["n"]
        else:
            ids = range(len(store["times"]))
            prefix = "r"
            n = int(store["n"])
        for t, i in zip(store["times"], ids):
            root = tn.MPS(n)
            root.tensors = [store[f"{prefix}{i}_{j}"] for j in range(n)]
            root.max_bond = root.bond_dimension()
            root.center = n - 1
            yield float(t), root


def diagnostics(root, model):
    report = {"stored_norm": float(tn.norm(root))}
    if root.n <= 8:
        x = matrix(root)
        w = np.linalg.eigvalsh((x + x.conj().T) / 2)
        report.update(
            hermitian_defect=float(np.linalg.norm(x - x.conj().T)),
            negative_part=float(np.linalg.norm(np.minimum(w, 0.0))),
        )
    if model == "pump":
        creator = dark_creation(root.n)
        annihilator = mpo.adjoint(creator)
        if root.n <= 8:
            q = multiply(creator, annihilator)
            p = np.eye(len(x)) - matrix(q)
            report["outside_empty_dark"] = float(np.linalg.norm(x - p @ x @ p))
        else:
            # Isometries between the occupied and empty dark sectors give
            # ||QX|| = ||dX|| and ||QXQ|| = ||dX d†||, Q=d†d.
            # Squaring these QR-based norms avoids taking the square root
            # of an overlap accumulated to absolute machine precision.
            left = multiply(annihilator, root)
            right = multiply(root, creator)
            both = multiply(left, creator)
            square = tn.norm(left) ** 2 + tn.norm(right) ** 2 - tn.norm(both) ** 2
            report["outside_empty_dark"] = float(np.sqrt(max(0.0, square)))
    return report


def main():
    table = []
    for model, folder in (
        ("pump", RESULTS / "pump"),
        ("s120", RESULTS / "spin" / "connected"),
    ):
        for path in sorted(folder.glob("*.npz")):
            if model == "pump":
                z = json.loads(path.with_suffix(".json").read_text())
                if z["case"]["n"] > 16 and z["case"]["cap"] > 8:
                    continue
                scores = z["events"]
            else:
                with gzip.open(path.with_suffix(".json.gz"), "rt") as f:
                    z = json.load(f)
                if z["spec"][0] > 8:
                    continue
                scores = z["scores"]
            clock = {r["t"]: r for r in scores}
            for t, x in read_roots(path):
                s = clock[t]
                info = diagnostics(x, model)
                floor = info.get("outside_empty_dark", 0.0)
                if (
                    floor > s["signed_upper"] + 1e-7
                    or info.get("negative_part", 0.0) > s["signed_upper"] + 1e-7
                ):
                    raise ValueError(
                        f"Branch floor exceeds the published signed bound in {path.name} at {t}"
                    )
                table.append(
                    dict(
                        model=model,
                        file=path.name,
                        n=x.n,
                        t=t,
                        signed_lower=s["signed_lower"],
                        signed_upper=s["signed_upper"],
                        **info,
                    )
                )
    keys = dict.fromkeys(k for row in table for k in row)
    with (RESULTS / "branch_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    print(len(table), "archived sign and support checks")


if __name__ == "__main__":
    main()
