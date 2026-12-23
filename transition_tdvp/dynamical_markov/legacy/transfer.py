"""Six-spin transfer checks of the opt-in full-core tangent on legacy generators."""

from dataclasses import replace
from functools import partial
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from factor_tdvp.tangent_solver import matrix
from ...coherent import _CREATE, _spin_at, make_fermion
from ...compact_siip.blocks import FullCore, ProductSum, apply_mpo
from ...general_offcritical.spin import generator_cores
from ...loss_siip import spin, ring, gaussian_study
from ...loss_siip.integrate import evolve
from ...loss_siip.study import EXTENDED
from ...swssb_tables import ABSORB, SCRAMBLE
from ...swssb_unconditioned.reference import populations
from .replay import write

HERE = Path(__file__).resolve().parent
N = 6
CASES = [
    ("SWSSB", "seeded"),
    ("SWSSB", "pair"),
    ("S120", "biased"),
    ("S120", "pair"),
    ("pump", "vacuum"),
    ("pump", "thermal"),
]


def events(n, alpha):
    """On each triple, read its input word and resample from the event table.

    This defines a CP map on arbitrary inputs, preserving all spectator
    matrix elements. The generator sums map minus identity around the ring.
    """
    transition = (1 - alpha) * np.kron(ABSORB, np.eye(2)) + alpha * SCRAMBLE
    labels = np.arange(2**n).reshape((2,) * n)
    groups = [
        np.moveaxis(labels, [i, (i + 1) % n, (i + 2) % n], [0, 1, 2]).reshape(8, -1)
        for i in range(n)
    ]
    indices = [(g[:, :, None], g[:, None, :]) for g in groups]

    def source(rho):
        result = -n * rho
        for ix in indices:
            part = rho[ix]
            result[ix] += (transition @ part.reshape(8, -1)).reshape(part.shape)
        return result

    return source


def export_angle(theta):
    """Signed Fock-space export of a Gaussian S-II-P coordinate."""
    angle, u = np.linalg.eigh(theta)
    n = len(angle)
    y = np.zeros((2**n, 2**n))
    y[0, 0] = np.cos(angle).prod()
    for k in range(1, n + 1):
        occ = np.array(list(combinations(range(n), k)))
        ids = np.sum(1 << (n - 1 - occ), axis=1)
        block = np.linalg.det(u[occ[:, None, :, None], occ[None, :, None, :]])
        mask = np.zeros((len(ids), n), bool)
        np.put_along_axis(mask, occ, True, axis=1)
        w = np.prod(np.where(mask, np.sin(angle), np.cos(angle)), axis=1)
        y[np.ix_(ids, ids)] = (block * w) @ block.T
    return y


def load(name, prep):
    if name == "SWSSB":
        return ring.Adapter(N, 0.8, prep), lambda x: np.diag(x.mps().dense()), np.arange(5) / 4
    if name == "S120":
        return spin.Adapter(N, prep, cap=EXTENDED.cap), matrix, np.arange(9) / 8
    t = 0.001 if prep == "vacuum" else 1.0
    clocks = [t] + list((0.0 if prep == "vacuum" else t) + np.arange(1, 5) / 8)
    return gaussian_study.supplied(N, prep, t), export_angle, clocks


def generator(name):
    if name == "SWSSB":
        return events(N, 0.8)
    if name == "S120":
        return partial(apply_mpo, generator_cores(N, 0.0))
    create = [_spin_at(N, i, _CREATE, True) for i in range(N)]
    return ProductSum(None, [x + y for x, y in zip(create, create[1:])])


def reference(name, prep, times):
    if name == "SWSSB":
        return [np.diag(np.sqrt(p)) for p in populations(N, 0.8, times, prep)]
    if name == "S120":
        return [spin.reference(N, prep, t) for t in times]
    chain = make_fermion(N)
    return [chain.reference_root(t) for t in times]


def run(case, variant, subdivisions=1):
    name, prep = case
    start = perf_counter()
    model, unpack, clocks = load(*case)
    if variant == "full-core":
        model = FullCore(unpack(model.initial()).astype(complex), generator(name))
        unpack = model.unpack
    init = perf_counter() - start
    states, stats = evolve(model, clocks, replace(EXTENDED, subdivisions=subdivisions))
    stats["setup"] += init
    start = perf_counter()
    times = [t for t, x in states]
    assert set(clocks) <= set(times) and len(times) == 1 + stats["steps"]
    targets = reference(name, prep, times)
    rows = []
    key = dict(family=name, prep=prep, n=N, solver=variant)
    for (t, x), goal in zip(states, targets):
        y = unpack(x)
        if not rows:
            initial = y
        err = np.linalg.norm(y - goal)
        ev = np.linalg.eigvalsh((y + y.conj().T) / 2)
        rows.append(
            dict(
                **key,
                t=t,
                error=err,
                norm_drift=abs(np.linalg.norm(y) - 1),
                skew=np.linalg.norm(y - y.conj().T),
                negative=np.linalg.norm(ev[ev < 0.0]),
            )
        )
    assert len(states) == len(rows) and np.isfinite([r["error"] for r in rows]).all()
    stats["observer"] = perf_counter() - start
    peak = max(rows, key=lambda r: r["error"])
    return (
        dict(
            **key,
            **stats,
            peak=peak["error"],
            peak_t=peak["t"],
            final=rows[-1]["error"],
            worst_negative=max(r["negative"] for r in rows),
        ),
        rows,
        initial,
    )


def main():
    summary, detail, repeats, refinement = [], [], [], []
    for case in CASES:
        old = None
        variants = ("legacy", "full-core")
        for i in range(3):
            for variant in variants if i % 2 == 0 else variants[::-1]:
                stats, rows, y = run(case, variant)
                if old is None:
                    old = y
                assert np.linalg.norm(y - old) < 1.0e-12
                if i == 0:
                    summary.append(stats)
                    detail.extend(rows)
                    print(case, variant, stats["peak"], stats["seconds"], flush=True)
                repeats.append(dict(repeat=i + 1, **stats))
        for subdivisions in (2, 4):
            stats, rows, y = run(case, "full-core", subdivisions)
            assert np.linalg.norm(y - old) < 1.0e-12
            refinement.append(dict(subdivisions=subdivisions, **stats))
    write(HERE / "transfer.csv", summary)
    write(HERE / "transfer_endpoints.csv", detail)
    write(HERE / "transfer_timing.csv", repeats)
    write(HERE / "transfer_refinement.csv", refinement)


if __name__ == "__main__":
    main()
