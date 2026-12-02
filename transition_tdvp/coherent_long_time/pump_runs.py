"""Deterministic scalable pump runs, spatial exports and separate physical controls."""

import argparse
import json
from decimal import Decimal
from pathlib import Path
from time import perf_counter

import numpy as np

from .pump import PumpRoot
from .pump_enclosure import step_upper, hole_upper, add_upper
from .pump_holes import hole_mpo
from .pump_schmidt import schmidt_mpo


OUT = Path(__file__).with_name("results") / "pump"


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")


def times(n):
    return sorted(
        set(
            [
                0.0,
                2.0**-10,
                0.125,
                0.5,
                2.0,
                8.0,
                32.0,
                128.0,
                n * n / 4.0,
                float(n * n),
                4.0 * n * n,
            ]
        )
    )


def path(n, certify=True, save=False):
    root = PumpRoot.vacuum(n)
    grid = times(n)
    rows, roots, total = [], [root], Decimal(0)
    for start, end in zip(grid, grid[1:]):
        tick = perf_counter()
        new = root.advance(end - start)
        evolve_seconds = perf_counter() - tick
        tick = perf_counter()
        inc = step_upper(root, new, end - start) if certify else None
        if certify:
            total = add_upper(total, inc)
        rows.append(
            dict(
                n=n,
                t=end,
                dt=end - start,
                evolution_seconds=evolve_seconds,
                audit_seconds=perf_counter() - tick,
                step_upper=str(inc) if certify else None,
                path_upper=str(total) if certify else None,
                dark_occupation=float(new.filled[0] ** 2),
                root_bytes=new.filled.nbytes + new.empty.nbytes,
                stationary_cp=new.stationary_distance(),
            )
        )
        root = new
        roots.append(new)
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            OUT / f"n{n}_modal.npz",
            t=grid,
            empty=np.asarray([x.empty for x in roots]),
            filled=np.asarray([x.filled for x in roots]),
        )
    return rows, dict(zip(grid, roots))


def archived(n, t):
    with np.load(OUT / f"n{n}_modal.npz") as data:
        i = list(data["t"]).index(t)
        return PumpRoot(data["empty"][i], data["filled"][i])


def save_mpo(state, name):
    np.savez_compressed(
        OUT / name, **{f"x{i}": core for i, core in enumerate(state.tensors)}
    )


def modal_group():
    rows = []
    for n in (4, 6, 8, 12, 16, 32, 64, 128, 256, 1024, 4096, 65536):
        data, _ = path(n, certify=n <= 4096, save=True)
        rows.extend(data)
        write("modal.jsonl", rows)


def holes_group():
    rows = []
    ledger = {
        (z["n"], z["t"]): z["path_upper"]
        for z in map(json.loads, (OUT / "modal.jsonl").read_text().splitlines())
    }
    for n in (4, 8, 16, 32, 64, 128, 256, 1024, 4096):
        for t in sorted(set([8.0, 32.0, n * n / 4.0, float(n * n), 4.0 * n * n])):
            root = archived(n, t)
            tick = perf_counter()
            state, report = hole_mpo(root, target=1e-4)
            elapsed = perf_counter() - tick
            row = dict(n=n, t=t, seconds=elapsed, target=1e-4, **report)
            if state is not None:
                tick = perf_counter()
                enclosure = hole_upper(root, 1e-4, report, state)
                row.update(**enclosure, audit_seconds=perf_counter() - tick)
                row["signed_physical_upper"] = str(
                    add_upper(Decimal(ledger[n, t]), Decimal(enclosure["export_upper"]))
                )
                row["target_certified"] = Decimal(
                    row["signed_physical_upper"]
                ) <= Decimal("0.0001")
                if n == 1024 and t == n * n:
                    save_mpo(state, "n1024_T1048576_physical.npz")
            rows.append(row)
            write("holes.jsonl", rows)


def schmidt_group():
    rows = []
    for n in (4, 8, 16, 32, 64, 128):
        caps = (8, 16) if n == 4 else (32, 64, 128) if n < 64 else (64, 128, 256)
        for t in (0.125, 0.5, 2.0, 8.0, 32.0, 128.0):
            for cap in caps:
                # Bound the expensive largest cases to the two long/intermediate checkpoints.
                if n == 128 and (t not in (8.0, 128.0) or cap == 256):
                    continue
                if n == 64 and cap == 256 and t not in (8.0, 32.0):
                    continue
                root = archived(n, t)
                clock = perf_counter()
                m, report = schmidt_mpo(root, cap)
                row = dict(n=n, t=t, cap=cap, seconds=perf_counter() - clock, **report)
                if n <= 8:
                    from factor_tdvp.tangent_solver import matrix
                    from ..coherent import make_fermion

                    y = matrix(m)
                    ref = make_fermion(n).reference_root(t)
                    row.update(
                        actual_signed=float(np.linalg.norm(y - ref)),
                        hermiticity=float(np.linalg.norm(y - y.T)),
                        negative_part=float(
                            np.linalg.norm(
                                np.minimum(np.linalg.eigvalsh((y + y.T) / 2), 0.0)
                            )
                        ),
                    )
                if t == 8.0 and (n, cap) in {(8, 32), (32, 128)}:
                    save_mpo(m, f"n{n}_T8_physical.npz")
                rows.append(row)
                write("schmidt.jsonl", rows)


def extended_group():
    rows = []
    for t in (8.0, 128.0):
        clock = perf_counter()
        m, report = schmidt_mpo(archived(128, t), 256)
        rows.append(dict(n=128, t=t, cap=256, seconds=perf_counter() - clock, **report))
        write("extended.jsonl", rows)
        del m


def controls_group():
    from factor_tdvp.tangent_solver import matrix, tn
    from scipy.linalg import expm
    from ..coherent import make_fermion
    from ..spcg_galerkin_scaling.coherent_reference import gaussian_root_mpo

    rows = []
    for n in (4, 6, 8, 16, 32, 64):
        for t in (0.5, 8.0, 32.0):
            root = archived(n, t)
            # Direct physical single-particle exponential, without cosine modes.
            incidence = np.eye(n)[:-1] + np.eye(n, k=1)[:-1]
            cov = np.eye(n) - expm(-t * (incidence.T @ incidence))
            row = dict(
                n=n,
                t=t,
                covariance_max=float(
                    np.max(np.abs(root.covariance(np.arange(n)) - cov))
                ),
            )
            if n <= 8:
                export, _ = schmidt_mpo(root, 64)
                model = make_fermion(n)
                solver = matrix(export)
                row["dense_root_error"] = float(
                    np.linalg.norm(solver - model.reference_root(t))
                )
                row["density_fro"] = float(
                    np.linalg.norm(solver @ solver.conj().T - model.reference(t))
                )
            if n <= 16:
                export, rep = schmidt_mpo(root, 64)
                clock = perf_counter()
                old, trunc = gaussian_root_mpo(n, t, 64)
                diff = tn.distance(old, export)
                row.update(
                    circuit_seconds=perf_counter() - clock,
                    circuit_difference=diff,
                    circuit_truncation=trunc,
                    triangle_upper=diff + trunc,
                    difference_allowed=trunc + rep["signed_export_upper"],
                )
            rows.append(row)
            write("controls.jsonl", rows)


def gate_group():
    from .pump_export import physical_mpo
    from factor_tdvp.tangent_solver import tn

    rows = []
    for n, t, cap in ((8, 8.0, 32), (16, 8.0, 64), (32, 8.0, 64), (32, 32.0, 64)):
        root = archived(n, t)
        clock = perf_counter()
        older, diagnostics = physical_mpo(root, cap, 16)
        gate_seconds = perf_counter() - clock
        clock = perf_counter()
        new, report = schmidt_mpo(root, cap)
        new_seconds = perf_counter() - clock
        rows.append(
            dict(
                n=n,
                t=t,
                cap=cap,
                gate_seconds=gate_seconds,
                schmidt_seconds=new_seconds,
                difference=tn.distance(older, new),
                gate_bound=diagnostics["signed_export_upper"],
                schmidt_bound=report["signed_export_upper"],
                gates=diagnostics["gates"],
            )
        )
    write("gate_comparison.jsonl", rows)


def cmi_group():
    from scipy.special import entr
    from .pump import basis_rows

    rows = []
    for n in (16, 32, 64, 128, 256, 1024, 4096, 65536):
        for t in (0.5, 8.0, 128.0, float(n * n), 4.0 * n * n):
            root = archived(n, t)
            empty, filled = root.pairs()
            for width in (1, 4, 8, 16, 32):
                if width + 2 > n:
                    continue
                start = (n - width - 2) // 2
                u = basis_rows(n, np.arange(start, start + width + 2))
                p, q = u * filled, u * empty
                cov, hole = p @ p.T, q @ q.T

                def entropy(sl):
                    x = np.maximum(np.linalg.eigvalsh(cov[sl, sl]), 0.0)
                    y = np.maximum(np.linalg.eigvalsh(hole[sl, sl])[::-1], 0.0)
                    return float((entr(x / (x + y)) + entr(y / (x + y))).sum())

                cmi = (
                    entropy(slice(1, None))
                    + entropy(slice(None, -1))
                    - entropy(slice(1, -1))
                    - entropy(slice(None))
                )
                rows.append(
                    dict(
                        n=n,
                        t=t,
                        buffer=width,
                        cmi_nats=cmi,
                        geometry="centered finite-chain single-site endpoints",
                    )
                )
    write("cmi.jsonl", rows)


def switch_group():
    """Local rank opening of the old dark orbital at a later physical time."""
    n = 8
    root = archived(n, 8.0)
    new = root.advance(0.0625, dark_rate=0.8)
    delta = step_upper(root, new, 0.0625, dark_rate=0.8)
    phys, rep = schmidt_mpo(new, 256)
    from factor_tdvp.tangent_solver import matrix

    # Finite density channel from the incoming root, using the physical dark jump
    # together with the original Lindbladian via a sparse single-particle control.
    from ..coherent import make_fermion, _spin_at, _CREATE

    m = make_fermion(n)
    d = sum((-1.0) ** i * _spin_at(n, i, _CREATE, True) for i in range(n)) / np.sqrt(n)
    dark = (d @ d.conj().T).toarray()
    reference = m.reference_root(8.0 + 0.0625)
    q = np.exp(-0.8 * 0.0625)
    expected = np.sqrt(q) * reference + np.sqrt(1.0 - q) * (d @ reference @ d.conj().T)
    output = matrix(phys)
    wrong = np.sqrt(q) * reference - np.sqrt(1.0 - q) * (d @ reference @ d.conj().T)
    write(
        "switch.jsonl",
        [
            dict(
                n=n,
                t=8.0625,
                strict_local_upper=str(delta),
                signed=float(np.linalg.norm(output - expected)),
                wrong_branch=float(np.linalg.norm(wrong - expected)),
                same_density=float(np.linalg.norm(wrong @ wrong - expected @ expected)),
                occupied=float(np.trace(output @ output @ dark)),
                export_upper=rep["signed_export_upper"],
            )
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "groups",
        nargs="+",
        choices=(
            "modal",
            "holes",
            "schmidt",
            "controls",
            "switch",
            "gate",
            "cmi",
            "extended",
        ),
    )
    for group in parser.parse_args().groups:
        globals()[group + "_group"]()
