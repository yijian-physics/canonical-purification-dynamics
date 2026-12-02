"""Reproduce global guard measurements; independent scoring follows completed evolution."""

from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import argparse
import gzip
import json
import numpy as np
from . import control, spin, pump
from ..vacuum_spatial_tdvp.observers import score

OUT = Path(__file__).parent / "results" / "guard"
DEFAULT = control.Control()


def cases():
    out = {}
    for n, cap, window, T, mesh, eps in (
        (4, 8, 3, 32.0, 1.0, 0.001),
        (4, 8, 3, 32.0, 0.65, 0.001),
        (6, 8, 4, 32.0, 1.0, 0.01),
        (6, 8, 4, 32.0, 0.65, 0.01),
        (8, 6, 3, 0.00390625, 1.0, 0.01),
        (16, 4, 3, 0.001, 1.0, 0.01),
        (32, 4, 3, 0.001, 1.0, 0.02),
    ):
        cfg = spin.Config(
            n=n,
            cap=cap,
            work=2 * cap,
            window=window,
            factor_cap=min(10, 2 * cap),
            opening=2**-10,
            solver="arnoldi",
            metric="counter" if n <= 8 else "product",
            iterations=40 if n <= 6 else 16,
            mesh=mesh,
            target=T,
            rk=4 if n <= 6 else 2,
        )
        out[f"spin_{n}_{mesh}"] = (
            "spin",
            cfg,
            T,
            replace(DEFAULT, target=eps, blocks=(8, 32), retries=2),
        )
    for n, cap, limit, T, eps in (
        (8, 8, 96, 1 / 256, 0.003),
        (16, 6, 128, 1 / 256, 0.01),
        (32, 6, 512, 0.001, 0.01),
        (64, 4, 80, 1 / 65536, 0.01),
    ):
        cfg = spin.Config(
            n=n,
            cap=cap,
            work=2 * cap,
            window=3,
            factor_cap=8,
            opening=min(2**-12, T / 2),
            solver="arnoldi",
            metric="product",
            iterations=24,
            target=T,
            mesh=0.8,
        )
        out[f"spin_wide_{n}"] = (
            "spin",
            cfg,
            T,
            replace(
                DEFAULT,
                target=eps,
                blocks=(min(32, limit), limit),
                retries=2,
                seconds=110,
            ),
        )
    for n, cap, window, limit, T, eps in (
        (6, 16, 4, 32, 32.0, 1e-4),
        (8, 8, 4, 128, 0.125, 0.003),
        (8, 8, 4, 64, 1 / 256, 0.004),
        (16, 6, 4, 128, 1 / 512, 0.01),
    ):
        for mesh in (1.0, 0.66) if n == 6 else (1.0,):
            cfg = spin.Config(
                n=n,
                cap=cap,
                work=2 * cap,
                window=window,
                factor_cap=12 if n == 6 else 10,
                opening=2**-11 if n == 6 else 2**-10,
                solver="arnoldi",
                metric="counter",
                iterations=84 if n == 6 else 72,
                rk=4,
                mesh=mesh,
                target=T,
                adaptive_krylov=True,
            )
            gate = replace(
                DEFAULT,
                target=eps,
                blocks=(limit,),
                seed_first=True,
                retries=2,
                seconds=330,
            )
            out[f"frontier_{n}_{limit}_{mesh}"] = ("spin", cfg, T, gate)
    cfg = out["spin_4_1.0"][1]
    for tag, eps, limit, anchor in (
        ("local_only", 0.001, 8, False),
        ("small_check", 0.001, 2, True),
        ("loose", 0.004, 8, True),
        ("tight", 0.0001, 8, True),
    ):
        out[tag] = (
            "spin",
            cfg,
            0.125,
            replace(DEFAULT, target=eps, blocks=(limit,), anchor=anchor, retries=2),
        )
    cfg8 = spin.Config(
        n=8,
        cap=6,
        work=12,
        factor_cap=8,
        window=3,
        target=32.0,
        iterations=48,
        mesh=1.45,
        metric="counter",
        solver="arnoldi",
        adaptive_krylov=False,
        rk=2,
    )
    out["spin_eight_relax"] = (
        "spin",
        cfg8,
        32.0,
        replace(
            DEFAULT,
            target=0.01,
            blocks=(64, 128),
            stationary=True,
            seed_first=True,
            retries=2,
            seconds=330,
        ),
    )
    out["spin_eight_relax_fine"] = (
        "spin",
        replace(cfg8, mesh=0.85),
        32.0,
        out["spin_eight_relax"][3],
    )
    out["single_sector"] = (
        "spin",
        cfg,
        0.125,
        replace(DEFAULT, target=0.001, blocks=(8,), parity=False, retries=2),
    )
    for n in (4, 8, 16, 32):
        cfg = pump.Config(n=n, cap=6 if n > 4 else 12, work=12)
        out[f"pump_{n}"] = (
            "pump",
            cfg,
            0.00390625,
            replace(DEFAULT, target=0.01, blocks=(12, 48), retries=2),
        )
    out["continuous_short"] = (
        "spin",
        spin.Config(n=3, cap=4, work=8, opening=2e-6, window=2),
        4e-6,
        replace(DEFAULT, target=0.02, blocks=(4,), continuous=True),
    )
    return out


def run(tag):
    model, c, T, gate = cases()[tag]
    OUT.mkdir(parents=True, exist_ok=True)
    states = []
    rows = []
    start = perf_counter()
    grid = [z for z in (1 / 256, 0.01, 0.125, 0.5, 1.0, 2.0, 8.0) if z <= T]
    for t, x, row in control.evolve(model, c, T, gate, grid):
        row.update(t=t)
        rows.append(row)
        if row["accepted"]:
            states.append((t, x, row["upper"]))
    elapsed = perf_counter() - start
    verified = []
    testing = perf_counter()
    for t, x, hi in states:
        if c.n > 8:
            continue
        # Exact finite-chain oracle is isolated here and never enters the guard.
        d = score(
            "s120" if model == "spin" else "pump",
            t,
            x,
            basis="x" if model == "spin" else "z",
            dense_limit=8,
        )
        e = float(d["signed_upper"])
        if e > hi + 2e-7:
            raise AssertionError((model, c.n, t, e, hi))
        verified.append(dict(t=t, error=e))
    last = states[-1][0]
    summary = dict(
        tag=tag,
        model=model,
        n=c.n,
        target=gate.target,
        T=T,
        reached=last,
        complete=last == T,
        accepted=len(states) - 1,
        rejected=sum(not r["accepted"] for r in rows),
        accepted_bound=max(r["peak"] for r in rows if r["accepted"]),
        observed=max((q["error"] for q in verified), default=None),
        seconds=elapsed,
        check_seconds=sum(q.get("check_seconds", 0) for q in rows),
        scoring_seconds=perf_counter() - testing,
    )
    with gzip.open(OUT / (tag + ".json.gz"), "wt") as f:
        json.dump(
            dict(
                config=asdict(c),
                control=asdict(gate),
                summary=summary,
                steps=rows,
                offline=verified,
            ),
            f,
            separators=(",", ":"),
            allow_nan=False,
        )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="*")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, args.tags or list(cases())))
