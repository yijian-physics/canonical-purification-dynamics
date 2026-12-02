"""Connected cluster-chain test of the arbitrary Liouvillian MPO entry point.

Physical jumps are Z_(j-1) X_j Z_(j+1) and Z_j. A nearest-neighbor CZ circuit
maps these to independent X and Z jumps, supplying an independent exact
reference for every N. Evolution uses generator rails, the initial MPO and optional local jump terms.
"""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn
from ..unified_siip.adaptive import Config, evolve
from .mpo import MPOModel
from .solver import SolverConfig

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0])


def generator(n):
    unit = np.eye(4)
    xx, zz = np.kron(X, X), np.kron(Z, Z)
    cores = []
    for j in range(n):
        w = np.zeros((4, 4, 4, 4))
        w[0, :, :, 0] = w[3, :, :, 3] = unit
        w[0, :, :, 1] = zz
        w[1, :, :, 2] = 0.8 * xx
        w[2, :, :, 3] = zz
        w[0, :, :, 3] = 0.4 * zz - 1.2 * unit
        if j == 0:
            w[0, :, :, 2] = 0.8 * xx
            w = w[:1]
        if j == n - 1:
            w[1, :, :, 3] = 0.8 * xx
            w = w[:, :, :, 3:]
        cores.append(w)
    return cores


def reference(n, t):
    # Each physical matrix element picks up the CZ sign on bra and ket bonds.
    signs = np.array(
        [
            [(-1) ** ((p // 2) * (q // 2) + (p % 2) * (q % 2)) for q in range(4)]
            for p in range(4)
        ]
    )
    out = tn.MPS(n, max_bond=4)
    out.tensors = []
    for j in range(n):
        rho = (
            I
            + (0.24 + 0.03 * np.cos(j)) * np.exp(-0.8 * t) * X
            + 0.11 * np.sin(0.5 + j) * np.exp(-2.4 * t) * Y
            + 0.16 * np.exp(-1.6 * t) * Z
        ) / 2
        eig, u = np.linalg.eigh(rho)
        root = ((u * np.sqrt(eig)) @ u.conj().T).ravel()
        core = np.einsum("lp,p,pr->lpr", signs, root, np.eye(4))
        if j == 0:
            core = core[:1]
        if j == n - 1:
            core = core.sum(axis=-1, keepdims=True)
        out.tensors.append(core)
    out.center = n - 1
    return out


def local_terms(n):
    from .local_response import LocalResponse

    terms = []
    for j in range(n):
        start = max(0, j - 1)
        stop = min(n, j + 2)
        k = z = np.array([[1.0]])
        for site in range(start, stop):
            k = np.kron(k, X if site == j else Z)
            z = np.kron(z, Z if site == j else I)
        terms.append(
            (
                start,
                stop - start,
                lambda r, k=k, z=z: 0.8 * (k @ r @ k - r) + 0.4 * (z @ r @ z - r),
            )
        )
    return LocalResponse(terms)


def run(n, cap, iterations, T, seconds, rtol, atol, local=False):
    model = MPOModel(
        reference(n, 0), generator(n), seed=local_terms(n) if local else None
    )
    cfg = Config(
        opening=0,
        cap=cap,
        max_cap=cap,
        work_factor=2,
        adaptive_bond=False,
        atol=atol,
        step=0.05,
        max_dt=0.5,
        positivity_tol=0.01,
        seconds=seconds,
        reuse_endpoint_force=True,
        solver=SolverConfig(iterations=iterations, rtol=rtol),
    )
    rows = []
    checking = 0.0
    for t, x, record in evolve(
        model, T, cfg, checkpoints=[a for a in [0.125, 0.5, 1, 2, 4] if a <= T]
    ):
        row = dict(record, t=t)
        if row["accepted"]:
            tick = perf_counter()
            row["signed_error"] = float(tn.distance(x, reference(n, t)))
            checking += perf_counter() - tick
        rows.append(row)
    accepted = [r for r in rows if r["accepted"]]
    stages = [s for r in rows for s in r["stages"] if not s.get("reused")]
    peak = max(r["signed_error"] for r in accepted)
    summary = dict(
        n=n,
        local_response=local,
        T=T,
        reached=accepted[-1]["t"],
        peak=peak,
        passed=accepted[-1]["t"] == T and peak <= 0.01,
        terminal=accepted[-1]["signed_error"],
        peak_bond=max(r["bond"] for r in accepted),
        evolution_seconds=rows[-1]["seconds"],
        observer_seconds=checking,
        steps=len(accepted) - 1,
        fresh_forces=len(stages),
        matvecs=sum(s["matvecs"] for s in stages),
        converged=sum(s["converged"] for s in stages),
    )
    out = (
        Path(__file__).parent
        / "results"
        / f"cluster_{'local_' if local else ''}n{n}_c{cap}_i{iterations}_t{T:g}_r{rtol:g}_a{atol:g}.json.gz"
    )
    with gzip.open(out, "wt") as f:
        json.dump(
            dict(config=asdict(cfg), summary=summary, rows=rows),
            f,
            default=lambda z: z.item(),
            allow_nan=False,
        )
    print(json.dumps(summary, default=lambda z: z.item()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--cap", type=int, default=6)
    p.add_argument("--iterations", type=int, default=24)
    p.add_argument("--T", type=float, default=4.0)
    p.add_argument("--seconds", type=float, default=120.0)
    p.add_argument("--rtol", type=float, default=1e-4)
    p.add_argument("--atol", type=float, default=3e-4)
    p.add_argument("--local", action="store_true")
    a = p.parse_args()
    for n in a.n:
        run(n, a.cap, a.iterations, a.T, a.seconds, a.rtol, a.atol, a.local)
