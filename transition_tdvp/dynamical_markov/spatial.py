"""Frozen physical-site S-II-P scaling tests. References run after evolution."""

import argparse
from dataclasses import replace
import csv
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import expm

from factor_tdvp.tangent_solver import mpo, tn
from ..compact_siip.force import MPOModel
from ..compact_siip.tensor import distance
from ..loss_siip.integrate import evolve
from ..loss_siip.study import EXTENDED
from ..pump_scaling.kernels import round_root
from .model import Frozen, TC, generator, terms


def single_jump(n, h, H, L):
    """Positive first-event mixture for distinct orthogonal bit-flip outcomes.

    Build the MPO sum in physical space with one path per jump. Apply all
    Hamiltonian rotations once by physical conjugation. No initial noise.
    """
    if h <= 0 or h * sum(g for g, op in L) >= 1:
        raise ValueError("opening must leave positive no-event probability")
    zero = np.diag([1.0, 0.0])
    seen = {()}
    paths = [(np.sqrt(1.0 - h * sum(g for g, op in L)), {0: zero})]
    for g, op in L:
        sites = tuple(sorted(op))
        if (
            not sites
            or sites in seen
            or any(abs(u[0, 0]) > 1.0e-14 or abs(abs(u[1, 0]) - 1) > 1.0e-14 for u in op.values())
        ):
            raise ValueError("single-jump outputs must be distinct orthogonal words")
        seen.add(sites)
        paths.append((np.sqrt(g * h), {j: u @ zero @ u.conj().T for j, u in op.items()}))
    rails = [[k for k, (_, p) in enumerate(paths) if min(p) <= i < max(p)] for i in range(-1, n)]
    y = tn.MPS(n, max_bond=2 * EXTENDED.cap)
    y.tensors = []
    for i in range(n):
        left, right = rails[i : i + 2]
        w = np.zeros((len(left) + 2, 4, len(right) + 2), complex)
        w[0, :, 0] = w[-1, :, -1] = zero.ravel()
        for k, (weight, p) in enumerate(paths):
            if min(p) <= i <= max(p):
                u = 0 if i == min(p) else 1 + left.index(k)
                v = -1 if i == max(p) else 1 + right.index(k)
                w[u, :, v] += (weight if u == 0 else 1) * p.get(i, zero).ravel()
        if i == 0:
            w = w[:1]
        if i == n - 1:
            w = w[:, :, -1:]
        y.tensors.append(w)
    y.move_center(n - 1)
    for c, op in H:
        width = max(op) - min(op) + 1
        Hloc = np.array([[1.0]])
        for j in range(min(op), max(op) + 1):
            Hloc = np.kron(Hloc, op.get(j, np.eye(2)))
        u = expm(-1j * c * h * Hloc)
        # Input and output are paired in local (row,col) order.
        order = [
            offset + idx
            for offset in (0, 2 * width)
            for j in range(width)
            for idx in (j, j + width)
        ]
        gate = np.kron(u, u.conj()).reshape((2,) * (4 * width)).transpose(order)
        y.apply_gate(min(op), width, gate.reshape(4**width, 4**width))
    return round_root(y, EXTENDED.cap, relative_tol=1.0e-10)


class Limited(Frozen):
    def __init__(self, y, g, seconds):
        self.stats = []
        self.deadline = perf_counter() + seconds
        self.max_work = 0
        self.latest = y
        self.cuts = []
        self.compression = 0.0
        MPOModel.__init__(self, y, g)

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        if perf_counter() > self.deadline:
            raise TimeoutError("force budget")
        self.max_work = max(self.max_work, work)
        return super().force(x, t, cap, work, solver_cfg, prior)

    def retract(self, x, cap):
        tick = perf_counter()
        self.latest, cut = super().retract(x, cap)
        self.cuts.append(cut)
        self.compression += perf_counter() - tick
        return self.latest, cut


def run(n, h, end, seconds, variant="coherent"):
    tick = perf_counter()
    H, L = terms(n, 0.0)
    y, cut = single_jump(n, h, H if variant not in ("jump", "short", "moderate") else [], L)
    if variant == "prune":
        y, extra = round_root(y, EXTENDED.cap, relative_tol=5.0e-4)
        cut += extra
    opening = perf_counter() - tick
    tick = perf_counter()
    model = Limited(y, generator(n, H, L), seconds)
    setup = perf_counter() - tick
    ts = [h] + [t for t in (0.001, 0.01, 0.2, TC, 1.0) if h < t < end] + [end]
    logs = [(h, model.initial(), 0.0, 0, 0)]

    def record(t, elapsed, calls, rejected):
        logs.append((t, model.latest, elapsed, calls, rejected))
        print("accepted", n, h, t, calls, rejected, elapsed, flush=True)

    tick = perf_counter()
    status = "complete"
    try:
        cfg = replace(EXTENDED, iterations={"short": 8, "moderate": 16}.get(variant, 48))
        states, _ = evolve(model, ts, cfg, record=record)
        assert all(x is y and t == u for (t, x), (u, y, *_) in zip(states, logs))
    except TimeoutError:
        status = "timeout"
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
        status = str(e)
    evolution = perf_counter() - tick

    # Observer-only phase.
    from .reference import root_mpo

    tick = perf_counter()
    rows = []
    for t, y, elapsed, calls, rejected in logs:
        rows.append(
            dict(
                n=n,
                h=h,
                t=t,
                elapsed=elapsed,
                calls=calls,
                retries=rejected,
                bond=y.bond_dimension(),
                norm_drift=abs(tn.norm(y) - 1.0),
                skew=distance(y, mpo.adjoint(y)),
                error=distance(y, root_mpo(n, t)),
            )
        )
    observer = perf_counter() - tick
    peak = max(rows, key=lambda r: r["error"])
    first = next((r["t"] for r in rows if r["error"] + 2.0e-6 >= 0.01), "")
    stats = model.stats

    def total(k):
        return sum(r[k] for r in stats)

    return rows, dict(
        n=n,
        h=h,
        target=end,
        budget=seconds,
        status=status,
        reached=logs[-1][0],
        steps=len(logs) - 1,
        opening=opening,
        setup=setup,
        evolution=evolution,
        observer=observer,
        opening_cut=cut,
        open_error=rows[0]["error"],
        peak=peak["error"],
        peak_t=peak["t"],
        first_fail=first,
        force_calls=len(stats),
        work_cap=model.max_work,
        build=total("build_seconds"),
        solve=total("solve_seconds"),
        compress=total("round_seconds") + model.compression,
        max_dim=max((s["dimension"] for s in stats), default=0),
        peak_bond=max(a["bond"] for a in rows),
        force_bond=max((s["force_bond"] for s in stats), default=0),
        max_cut=max(model.cuts, default=0),
        minres=total("iterations"),
        misses=sum(not s["converged"] for s in stats),
        max_residual=max((s["relative_residual"] for s in stats), default=0),
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int)
    parser.add_argument("--h", type=float, default=2.0e-4)
    parser.add_argument("--end", type=float, default=1.2)
    parser.add_argument("--seconds", type=float, default=100.0)
    parser.add_argument(
        "--variant", choices=["coherent", "prune", "jump", "short", "moderate"], default="coherent"
    )
    args = parser.parse_args()
    rows, summary = run(**vars(args))
    print(summary)
    out = Path(__file__).parent / "spatial_data"
    out.mkdir(exist_ok=True)
    for name, data in [("endpoints", rows), ("cost", [summary])]:
        suffix = "" if args.variant == "coherent" else f"_{args.variant}"
        path = out / f"n{args.n}_h{args.h}{suffix}_{name}.csv"
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(data)


if __name__ == "__main__":
    main()
