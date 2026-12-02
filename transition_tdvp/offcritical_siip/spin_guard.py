"""Signed endpoint control from a bounded physical-sector anchor and stationarity."""

import argparse, csv, gzip, json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import numpy as np
from .spin import Config, initial, opening, step, OBS, plateau_step
from .spin_score import enclose

OUT = Path(__file__).with_name("results") / "spin"


def evolve(cfg, target, sector_limit=128, retries=3):
    """Yield accepted states and every rejection; the exact channel is only a checker."""
    if not np.isfinite(target) or target <= 0 or not 1 <= sector_limit or retries < 0:
        raise ValueError("positive guard budgets required")
    t = 0.0
    y = initial(cfg)
    prev = None
    peak = 0.0
    start = perf_counter()
    yield t, y, dict(kind="initial", accepted=True, t=t, upper=0.0, peak=0.0)
    for end in sorted({cfg.target, *(z for z in OBS if z <= cfg.target)}):
        while t < end:
            h = (
                min(cfg.opening, end)
                if t == 0
                else min(0.16 * cfg.mesh, (np.sqrt(t) + 0.034 * cfg.mesh) ** 2 - t)
            )
            if t and t < 0.125:
                h = min(h, t * cfg.relative * (2 + cfg.relative))
            if cfg.plateau and t >= 1:
                h = max(h, plateau_step(y))
            h = min(h, end - t)
            for attempt in range(retries + 1):
                if t + h == t or perf_counter() - start > cfg.budget:
                    yield t, y, dict(kind="budget", accepted=False, t=t, stop=True)
                    return
                tic = perf_counter()
                if t == 0:
                    trial, _, _ = opening(cfg, h)
                    new_prior = None
                else:
                    trial, new_prior, _ = step(y, t, h, cfg, prev)
                elapsed = perf_counter() - tic
                tic = perf_counter()
                t1 = end if h == end - t else t + h
                q = enclose(trial, t1, cfg.gamma, sector_limit=sector_limit)
                if not (
                    np.isfinite(q["upper"])
                    and np.isfinite(q["lower"])
                    and 0 <= q["lower"] <= q["upper"] + 1e-11
                ):
                    raise ArithmeticError("invalid global interval")
                ok = q["upper"] <= target
                row = dict(
                    kind="opening" if t == 0 else "smooth",
                    proposed=t1,
                    accepted=ok,
                    attempt=attempt + 1,
                    evolution_seconds=elapsed,
                    checking_seconds=perf_counter() - tic,
                    **q,
                )
                if ok:
                    t, y, prev = t1, trial, new_prior
                    peak = max(peak, q["upper"])
                    yield t, y, dict(row, t=t, peak=peak)
                    break
                yield (
                    t,
                    y,
                    dict(
                        row,
                        t=t,
                        peak=peak,
                        stop=attempt == retries,
                        reason="measured failure"
                        if q["lower"] > target
                        else "unresolved bound",
                    ),
                )
                if attempt == retries:
                    return
                h /= 2


def cases():
    out = {}
    for n in (16, 32, 64):
        for g in (0.0, 1.0):
            for horizon, target in ((2**-18, 0.001), (2**-15, 0.01)):
                cfg = Config(
                    n=n,
                    gamma=g,
                    target=horizon,
                    opening=horizon / 4,
                    window=3,
                    factor_cap=6,
                    cap=5,
                    work=10,
                    mesh=1.0,
                    relative=0.30,
                    iterations=6,
                    metric="product",
                    rk=1,
                    balance=False,
                    excitation_until=0.01,
                    trust=0.02,
                    plateau=False,
                    budget=120,
                )
                out[f"s{n}_g{int(g)}_e{target}"] = (cfg, target, 80)
    for n in (4, 6, 8):
        for mesh in (1.45, 0.85):
            cfg = Config(
                n=n,
                cap=6,
                work=12,
                iterations=40,
                rk=2,
                mesh=mesh,
                factor_cap=8,
                opening=2**-10,
                target=8.0,
                gamma=1.0,
                budget=170,
            )
            out[f"long{n}_m{mesh}"] = (cfg, 0.001, 256)
    for n in (32, 64):
        cfg, target, limit = out[f"s{n}_g1_e0.001"]
        out[f"short{n}"] = (replace(cfg, target=2**-19, opening=2**-21), target, limit)
    return out


def run(name):
    cfg, target, limit = cases()[name]
    rows = []
    start = perf_counter()
    for t, x, r in evolve(cfg, target, limit):
        rows.append(r)
    a = [r for r in rows if r["accepted"]]
    s = dict(
        case=name,
        n=cfg.n,
        gamma=cfg.gamma,
        cap=cfg.cap,
        work=cfg.work,
        target=target,
        T=cfg.target,
        reached=t,
        complete=t == cfg.target,
        accepted=len(a) - 1,
        rejections=len(rows) - len(a),
        max_bound=max(r["peak"] for r in a),
        max_sector=max((r.get("sector_dimension", 0) for r in rows), default=0),
        max_sector_budget=limit,
        seconds=perf_counter() - start,
        evolution_seconds=sum(r.get("evolution_seconds", 0.0) for r in rows),
        checking_seconds=sum(r.get("checking_seconds", 0.0) for r in rows),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / (name + ".guard.gz"), "wt") as f:
        json.dump(dict(config=asdict(cfg), summary=s, rows=rows), f, allow_nan=False)
    print(s, flush=True)


def aggregate():
    rows = [
        json.load(gzip.open(f, "rt"))["summary"] for f in sorted(OUT.glob("*.guard.gz"))
    ]
    if rows:
        with (OUT / "guards.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="*")
    a = p.parse_args()
    for name in a.cases:
        run(name)
    aggregate()
