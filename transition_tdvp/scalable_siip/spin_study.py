"""Reproducible, finite-budget S120 physical-site trajectories and independent scoring."""

import argparse
import csv
import gzip
import json
from dataclasses import asdict, replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import matrix
from ..vacuum_spatial_tdvp.control import Chart, interleave
from ..vacuum_spatial_tdvp.observers import score, _dense_root
from .spin import Config, trajectory, opening, OBS

OUT = Path(__file__).with_name("results") / "spin"


def observe(t, x, floors=False, sector_limit=48):
    tic = perf_counter()
    row = score("s120", t, x, basis="x", dense_limit=8, sector_limit=sector_limit)
    obs = dict(
        lower=row["signed_lower"], upper=row["signed_upper"], method=row["method"]
    )
    if x.n <= 8 and t > 0 and floors:
        target = _dense_root("s120", x.n, t)
        cap = x.bond_dimension()
        a = interleave(target, x.n)
        obs["floor"] = float(
            max(
                np.linalg.norm(
                    np.linalg.svd(a.reshape(4**j, -1), compute_uv=False)[cap:]
                )
                for j in range(1, x.n)
            )
        )
        obs["ttsvd"] = float(
            np.linalg.norm(Chart.retract(target, x.n, cap).matrix() - target)
        )
        obs["negative"] = float(
            np.linalg.norm(np.minimum(0, np.linalg.eigvalsh(matrix(x))))
        )
    obs["observer_seconds"] = perf_counter() - tic
    return obs


def run(arg):
    tag, cfg = arg
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    status = "complete"
    begin = perf_counter()
    iterator = trajectory(cfg)
    evolution = 0.0
    saved = {}
    while True:
        start = perf_counter()
        try:
            t, x, r = next(iterator)
        except StopIteration:
            break
        except (TimeoutError, ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
            evolution += perf_counter() - start
            status = str(e)
            break
        evolution += perf_counter() - start
        focus = t in OBS or t in (cfg.opening, cfg.target) or t == 0
        if focus or cfg.n <= 6 or tag.startswith(("early", "path")):
            r["score"] = observe(
                t, x, focus, max(48, cfg.n + 1) if tag.startswith("early") else 48
            )
        rows.append(r)
        if focus:
            saved[t] = x
    if rows and "score" not in rows[-1]:
        rows[-1]["score"] = observe(rows[-1]["t"], x, True)
    if rows:
        saved[rows[-1]["t"]] = x
    arrays = {"times": list(saved)}
    for j, y in enumerate(saved.values()):
        for i, core in enumerate(y.tensors):
            arrays[f"r{j}_{i}"] = core
    if tag.startswith(("primary", "scaling", "refined", "guard", "early", "path")):
        np.savez_compressed(OUT / (tag + ".npz"), **arrays)
    scored = [r for r in rows if "score" in r]
    stages = [s for r in rows for s in r.get("stages", [])]
    header = dict(
        tag=tag,
        n=cfg.n,
        cap=cfg.cap,
        work=cfg.work,
        target=cfg.target,
        reached=rows[-1]["t"],
        steps=len(rows) - 2,
        scope="every stored state"
        if len(scored) == len(rows)
        else "checkpoints and last state",
        status=status,
        peak_lower=max(r["score"]["lower"] for r in scored),
        peak_upper=max(r["score"]["upper"] for r in scored),
        endpoint_lower=rows[-1]["score"]["lower"],
        endpoint_upper=rows[-1]["score"]["upper"],
        evolution_seconds=evolution,
        observer_seconds=sum(r["score"]["observer_seconds"] for r in scored),
        bond=max(r["bond"] for r in rows),
        matvecs=sum(s["matvecs"] for s in stages),
        source_bond=max((s["source_bond"] for s in stages), default=0),
        tangent_bond=max((s["tangent_bond"] for s in stages), default=0),
        max_dimension=max((s["dimension"] for s in stages), default=0),
    )
    with gzip.open(OUT / (tag + ".json.gz"), "wt") as f:
        json.dump(
            dict(config=asdict(cfg), summary=header, rows=rows), f, allow_nan=False
        )
    print(
        tag,
        status,
        header["reached"],
        header["peak_lower"],
        header["peak_upper"],
        round(evolution, 2),
        flush=True,
    )
    return header


def groups(name):
    base = Config(solver="doubled", adaptive_krylov=False)
    if name == "pilot":
        for metric in ("identity", "jacobi", "product", "counter"):
            yield (
                "pilot_" + metric,
                replace(base, metric=metric, cap=8, work=16, iterations=48),
            )
    if name == "arnoldi":
        for n, cap, it in ((4, 8, 32), (6, 8, 48), (8, 6, 48)):
            for m in ("product", "counter"):
                yield (
                    f"arnoldi_{n}_{m}",
                    replace(
                        base,
                        n=n,
                        cap=cap,
                        work=2 * cap,
                        window=3,
                        factor_cap=8,
                        metric=m,
                        iterations=it,
                        solver="arnoldi",
                        rk=2,
                        target=0.125,
                        budget=65,
                    ),
                )
    if name == "refined":
        for n, cap, width, h, k, T in (
            (4, 8, 3, 2**-11, 36, 32.0),
            (6, 8, 4, 2**-10, 64, 32.0),
            (6, 12, 4, 2**-10, 72, 0.125),
            (8, 8, 4, 2**-10, 72, 0.125),
        ):
            for mesh in (1.0, 0.65):
                yield (
                    f"refined_{n}_c{cap}_{mesh}",
                    replace(
                        base,
                        n=n,
                        cap=cap,
                        work=max(16, 2 * cap),
                        factor_cap=10,
                        iterations=k,
                        solver="arnoldi",
                        metric="counter",
                        opening=h,
                        window=width,
                        rk=4,
                        mesh=mesh,
                        target=T,
                        budget=170,
                    ),
                )
    if name == "prior":
        for n, cap, k, m, w, T in (
            (4, 8, 32, "counter", 3, 32.0),
            (6, 8, 36, "counter", 4, 1.0),
            (8, 6, 24, "counter", 3, 0.125),
            (16, 4, 18, "product", 3, 0.03125),
            (32, 4, 12, "product", 3, 0.01),
            (64, 4, 8, "product", 3, 1 / 256),
        ):
            for trust in (0.2, 0.0) if n <= 8 else (0.2,):
                yield (
                    f"prior_{n}_{trust}",
                    replace(
                        base,
                        n=n,
                        cap=cap,
                        work=2 * cap,
                        factor_cap=8,
                        iterations=k,
                        solver="arnoldi",
                        metric=m,
                        window=w,
                        excitation_until=0.125,
                        trust=trust,
                        target=T,
                        budget=80,
                    ),
                )
    if name == "path":
        for mesh in (1.45, 0.85):
            yield (
                f"path_long8_{mesh}",
                replace(
                    base,
                    n=8,
                    cap=6,
                    work=12,
                    factor_cap=8,
                    target=32,
                    window=3,
                    metric="counter",
                    iterations=48,
                    rk=2,
                    budget=280,
                    solver="arnoldi",
                    adaptive_krylov=True,
                    mesh=mesh,
                ),
            )
    if name == "frontier":
        for n, cap, h, w, it, T in (
            (6, 16, 2**-11, 4, 84, 32.0),
            (8, 12, 2**-11, 4, 80, 1.0),
            (8, 8, 2**-10, 4, 72, 32.0),
        ):
            for mesh in (1.0, 0.66):
                yield (
                    f"refined_frontier_{n}_c{cap}_{mesh}",
                    replace(
                        base,
                        n=n,
                        cap=cap,
                        work=2 * cap,
                        factor_cap=12,
                        iterations=it,
                        solver="arnoldi",
                        metric="counter",
                        window=w,
                        opening=h,
                        rk=4,
                        mesh=mesh,
                        target=T,
                        budget=230,
                        adaptive_krylov=True,
                    ),
                )
    if name == "early":
        for n in (8, 16, 32, 64, 96):
            for rel in (0.35, 0.20):
                yield (
                    f"early_{n}_{rel}",
                    replace(
                        base,
                        n=n,
                        cap=5,
                        work=10,
                        iterations=6,
                        solver="arnoldi",
                        metric="product",
                        window=3,
                        factor_cap=6,
                        opening=2**-20,
                        target=2**-16,
                        excitation_until=0.01,
                        trust=0.02,
                        relative=rel,
                        budget=90,
                        adaptive_krylov=True,
                    ),
                )
    if name == "scaling":
        for n in (4, 6, 8, 16, 32, 64):
            yield (
                "scaling_" + str(n),
                replace(
                    base,
                    n=n,
                    cap=4,
                    work=8,
                    factor_cap=4,
                    target=1 / 256,
                    iterations=12,
                    budget=35,
                    mesh=1.25,
                ),
            )
    if name == "primary":
        for n, cap in ((3, 4), (4, 8), (6, 8)):
            for mesh in (0.8, 0.5):
                yield (
                    f"primary_{n}_{mesh}",
                    replace(
                        base,
                        n=n,
                        cap=cap,
                        work=2 * cap,
                        factor_cap=cap,
                        target=32.0,
                        iterations=48,
                        mesh=mesh,
                        budget=120,
                    ),
                )
    if name == "ablate":
        cfg = replace(base, cap=8, work=16, factor_cap=8, iterations=48, mesh=0.8)
        for tag, diff in (
            ("one_site", dict(window=1, single=False)),
            ("no_single", dict(single=False)),
            ("no_balance", dict(balance=False)),
            ("cold", dict(warm=False)),
            ("base", {}),
        ):
            yield "ablate_" + tag, replace(cfg, **diff)


def aggregate():
    rows = []
    for path in sorted(OUT.glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            q = json.load(f)
        # The first tuning jobs predate the additional Arnoldi and startup switches.
        # Fill their original numerical defaults for standalone replay.
        cfg = q["config"]
        older = dict(
            solver="doubled",
            adaptive_krylov=q["summary"]["tag"].startswith(
                ("refined_frontier", "early", "refined_long")
            ),
            excitation_until=0.0,
            trust=0.0,
        )
        missing = {k: v for k, v in older.items() if k not in cfg}
        if missing:
            cfg.update(missing)
            with gzip.open(path, "wt") as f:
                json.dump(q, f, allow_nan=False)
        rows.append(q["summary"])
    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "group",
        choices=(
            "pilot",
            "scaling",
            "primary",
            "ablate",
            "custom",
            "aggregate",
            "arnoldi",
            "refined",
            "prior",
            "frontier",
            "path",
            "early",
        ),
    )
    p.add_argument("--config")
    p.add_argument("--tag")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.group == "aggregate":
        aggregate()
    else:
        jobs = (
            [(a.tag, Config(**json.loads(a.config)))]
            if a.group == "custom"
            else list(groups(a.group))
        )
        if a.workers == 1:
            for job in jobs:
                run(job)
        else:
            with ProcessPoolExecutor(a.workers) as pool:
                list(pool.map(run, jobs))
