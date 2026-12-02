"""Dissipative root-only error enclosures and stationary readout for S120."""

from pathlib import Path
import csv
import gzip
import json
import numpy as np
from factor_tdvp.tangent_solver import tn
from .tdvp import multiply, identity, scaled_length, true_scaled_gap
from .tdvp_run import ROOT


def diagonal(x):
    out = tn.MPS(x.n, max_bond=x.bond_dimension())
    out.tensors = [a * np.array([1, 0, 0, 1])[None, :, None] for a in x.tensors]
    return out


def final_receipt(x, t, off_error, lower):
    d = x.n
    scale = scaled_length(d)
    rho = multiply(x, x)
    diag = diagonal(rho)
    diag_error = scale * tn.distance(diag, tn.scale(identity(d), 1 / scale**2))
    numerical_off = scale * tn.distance(rho, diag)
    gap = lower + true_scaled_gap(d, t)
    bound = np.hypot(diag_error, off_error) / gap if gap > 0 and lower > 0 else None
    off_upper = numerical_off + off_error
    # The physical gap is nondecreasing for this unital semigroup. The
    # off-diagonal Frobenius residual decays at least exp(-4*tau), and identity
    # has scaled root lower bound one regardless of the incoming numerical sign.
    stationary_upper = off_upper / (1.0 + true_scaled_gap(d, t))
    return dict(
        endpoint_cp_upper=bound,
        diag_scaled_density=diag_error,
        off_scaled_error=off_error,
        numerical_off_scaled_density=numerical_off,
        stationary_from_here=stationary_upper,
        stationary_time_1e_6=t
        + max(0.0, np.log(max(stationary_upper, 1e-300) / 1e-6) / 4.0),
    )


def evaluate(path):
    data = json.load(gzip.open(path, "rt"))
    archive = path.with_name(path.name.replace(".json.gz", ".npz"))
    if not archive.exists():
        return None
    nodes = [r for r in data["rows"] if r["kind"] in ("opening", "accepted")]
    if not nodes:
        return None
    # The recorded whole source defect bounds its off-diagonal projection.
    off = nodes[0]["seed_scaled_density"]
    for r in nodes[1:]:
        off = np.exp(-4 * r["h"]) * off + r["increment"]
    n = data["case"]["n"]
    with np.load(archive) as z:
        t = z["times"][-1]
        idx = len(z["times"]) - 1
        cores = [z[f"x{idx}_{j}"] for j in range(n)]
    last = nodes[-1]
    if abs(t - last["t"]) > 1e-11:
        raise ValueError("terminal checkpoint archive mismatch")
    x = tn.MPS(n, max_bond=max(a.shape[-1] for a in cores))
    x.tensors = cores
    low = last.get("lower")
    receipt = final_receipt(x, t, off, low)
    return dict(
        run=path.name,
        n=n,
        start=data["case"]["start"],
        t=t,
        plain=last["cp_bound"],
        **receipt,
    )


def main():
    rows = [r for p in sorted(ROOT.glob("*.json.gz")) if (r := evaluate(p)) is not None]
    if not rows:
        return
    with (ROOT / "damped.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
