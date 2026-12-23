"""Spatial one-site projected evolution. The physical scheduler owns the clocks."""

import argparse
import csv
import gzip
import io
import resource
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from ..compact_siip import site
from .model import TIMES, X, terms

OUT = Path(__file__).with_name("crossing_data")
GUARD = 2e-6


@dataclass(frozen=True)
class Settings:
    opening: float = 0.001
    growth: float = 0.4
    step: float = 0.055
    ceiling: float = 0.22
    scale: float = 0.12
    exposure: float = 9.0
    cap: int = 12
    prune: float = 1.0e-7


RUNS = {
    "standard": Settings(),
    "refined": Settings(0.0005, 0.2, 0.0275, 0.11, 0.06, 11.0),
    "fast": Settings(0.001, 0.6, 0.09, 0.31, 0.18),
}


def spin(n, cfg):
    start = perf_counter()
    H, L = terms(n, 0.0)
    y = site.opening([[1.0, 0.0]] * n, H, L, cfg.opening, cfg.cap, cfg.prune)
    t = cfg.opening
    path = [(t, y, perf_counter() - start, [])]
    for end in TIMES:
        while t < end:
            h = min(cfg.growth * t, cfg.step, end - t)
            stats = []
            y = site.step(y, h, H, L, stats)
            t = end if t + h >= end - 1.0e-14 else t + h
            path.append((t, y, perf_counter() - start, stats))
    return path


def layer(y, t, cfg):
    """Fresh copy for each physical time. Retain the varying core per accepted step."""
    start = perf_counter()
    z = y.copy()
    r = 2 * np.exp(-t) - 1
    stop = cfg.exposure if abs(r) < 1.0e-14 else -0.5 * np.log(abs(r))
    records = []
    for j in range(0, len(y) - 1, 2):
        op = {j: X, j + 2: X}
        i, history, loss, res = site.channel(z, op, stop, ceiling=cfg.ceiling, scale=cfg.scale)
        z[i] = history[-1][1]
        tick = perf_counter()
        det = 0.0
        if r < -1.0e-14:
            z = site.conjugate(z, op)
            det = perf_counter() - tick
        records.append((i, history, r < -1.0e-14, det, loss, res, perf_counter() - start))
    return records


def run(n, cfg):
    path = spin(n, cfg)
    return path, {t: layer(y, t, cfg) for t, y, _, _ in path if t in TIMES}


def summary(n, cfg, data):
    path, layers = data
    calls = [s for t, y, timer, stats in path for s in stats]
    allb = [item for records in layers.values() for item in records]
    bsteps = sum(len(rec[1]) for rec in allb)
    ac = path[-1][2]
    bc = sum(g[-1][-1] for g in layers.values())
    return dict(
        n=n,
        **vars(cfg),
        opening_s=path[0][2],
        a_s=ac,
        b_s=bc,
        deterministic_s=sum(rec[3] for rec in allb),
        total_s=ac + bc,
        a_steps=len(path) - 1,
        b_steps=bsteps,
        a_forces=len(calls),
        b_forces=bsteps * 4,
        a_solves=sum(s[2] for s in calls),
        b_solves=bsteps * 4,
        a_leak=max(s[0] for s in calls),
        a_res=max(s[1] for s in calls),
        b_leak=max(rec[4] for rec in allb),
        b_res=max(rec[5] for rec in allb),
        stored=max(a.shape[-1] for _, y, _, _ in path for a in y),
        local_dim=max(a.size for _, y, _, _ in path for a in y),
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
    )


def observe(n, cfg, data):
    # No scored input is ever returned to a solver.
    from .spatial_reference import chain_distance, chain_overlap, prefix_root
    from .spatial_residual import relative_residual

    rows = []
    layers = []
    probes = []
    path, channels = data
    H, L = terms(n, 0.0)

    def check(y, t, kind, k=0, u=0.0, det=False, final=False):
        a = site.physical(y)
        ref = prefix_root(n, t, k + 1) if final else prefix_root(n, t, k, u, det)
        err = chain_distance(a, ref)
        drift = abs(np.sqrt(chain_overlap(a, a).real) - 1.0)
        rows.append(
            dict(
                n=n,
                t=t,
                kind=kind,
                k=k,
                u=u,
                det=int(det),
                final=int(final),
                error=err,
                norm_drift=drift,
            )
        )
        return err

    def probe(y, t, k, u, H, L, center=None):
        stats = []
        v = site.field(y, H, L, stats)
        if center is not None and list(v) != [center]:
            raise ArithmeticError("probe and accepted channel centers disagree")
        residual, scale = relative_residual(y, v, H, L, norms=True)
        probes.append(
            dict(
                n=n,
                t=t,
                k=k,
                u=u,
                projected=stats[0][1],
                ambient=residual / scale if scale else residual,
                absolute=residual,
                rhs=scale,
            )
        )

    billed = 0.0
    for t, y, elapsed, _ in path:
        a = check(y, t, "A")
        if t not in channels:
            continue
        probe(y, t, -1, 0.0, H, L)
        z = y.copy()
        peak = 0.0
        count = 0
        for k, (i, history, flip, det, loss, res, timer) in enumerate(channels[t]):
            op = {2 * k: X, 2 * k + 2: X}
            for idx, (u, core) in enumerate(history):
                z[i] = core
                last = idx == len(history) - 1
                err = check(z, t, "B", k, u, False, last and not flip)
                if k == n // 4 and (idx == 0 or idx == len(history) // 2 or last):
                    probe(z, t, k, u, [], [(1.0, op)], i)
                peak = max(peak, err)
                count += 1
            if flip:
                z = site.conjugate(z, op)
                err = check(z, t, "B", k, u, True, True)
                peak = max(peak, err)
        billed += timer
        layers.append(
            dict(
                n=n,
                t=t,
                a_error=a,
                b_peak=peak,
                b_final=err,
                b_steps=count,
                a_s=elapsed,
                layer_s=timer,
                standalone_s=elapsed + timer,
                amortized_s=elapsed + billed,
            )
        )
    return rows, layers, probes


def save(path, rows):
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data = text.getvalue().encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def experiment(n, mode, out=OUT):
    cfg = RUNS[mode]
    result = run(n, cfg)
    totals = summary(n, cfg, result)
    tick = perf_counter()
    history, table, probes = observe(n, cfg, result)
    worst = max(history, key=lambda r: r["error"])
    totals.update(
        observer_s=perf_counter() - tick,
        peak=worst["error"],
        peak_t=worst["t"],
        a_peak=max(r["error"] for r in history if r["kind"] == "A"),
        drift=max(r["norm_drift"] for r in history),
        passed=worst["error"] + GUARD < 0.01,
    )
    for tag, rows in (
        ("steps.csv.gz", history),
        ("times.csv", table),
        ("probe.csv", probes),
        ("summary.csv", [totals]),
    ):
        save(out / f"{mode}_{n}_{tag}", rows)
    print(mode, totals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, choices=(5, 7, 9, 17, 33, 65))
    p.add_argument("mode", choices=list(RUNS))
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    experiment(args.n, args.mode, args.out)
