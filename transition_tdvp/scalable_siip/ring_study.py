"""Ring scaling, fresh connected paths and exact-reference/Schmidt controls."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .ring import Config, evolve
from ..root_only_certified.ring_native import pack
from ..root_only_certified.ring_observer import vector
from ..adaptive_stabilized.scan_tdvp import parity_round
from ..spcg_galerkin_scaling.ring_reference import references
from ..optimized_comparison.ring_large import translation_lower


OUT = Path(__file__).with_name("results")
TIMES = (0.001, 0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0)
BASE = Config(
    n=6,
    alpha=0.44,
    cap=8,
    work=16,
    h=0.16,
    T=8.0,
    iterations=30,
    rtol=2e-8,
    certificate_order=0,
    target=0.0,
    fused=False,
)


def cases():
    for n in (6, 32, 64):
        yield (
            f"fusedproof_{n}",
            replace(
                BASE,
                n=n,
                cap=4,
                work=8,
                T=0.01,
                h=0.005,
                order=2,
                iterations=8,
                certificate_order=2,
                certificate_work=4,
                target=0.001,
                arithmetic="outward",
                fused=True,
            ),
        )
    for h in (0.12, 0.08):
        yield (
            f"leanproof_{h}",
            replace(
                BASE,
                n=6,
                T=8,
                h=h,
                cap=8,
                work=8,
                metric="identity",
                warm=False,
                certificate_order=4,
                certificate_work=8,
                target=0.001,
                arithmetic="outward",
                fused=True,
            ),
        )
    for n in (6, 16, 32, 64):
        yield (
            f"outward_{n}",
            replace(
                BASE,
                n=n,
                cap=4,
                work=8,
                T=0.01,
                h=0.005,
                order=2,
                iterations=8,
                certificate_order=2,
                certificate_work=4,
                target=0.001,
                arithmetic="outward",
            ),
        )
    for n, cap, h, T in (
        (8, 8, 0.14, 2),
        (12, 32, 0.14, 8),
        (14, 32, 0.22, 8),
        (14, 32, 0.14, 8),
        (16, 32, 0.22, 8),
    ):
        yield (
            f"fused_{n}_{h}",
            replace(
                BASE,
                n=n,
                cap=cap,
                work=min(48, 2 * cap),
                h=h,
                T=T,
                iterations=48,
                metric="product",
                visits=1024,
                fused=True,
            ),
        )
    for n, cap, h, T in (
        (8, 8, 0.14, 2),
        (12, 32, 0.14, 8),
        (14, 32, 0.22, 8),
        (14, 32, 0.14, 8),
        (16, 32, 0.22, 8),
    ):
        yield (
            f"direct_{n}_{h}",
            replace(
                BASE,
                n=n,
                cap=cap,
                work=min(48, 2 * cap),
                h=h,
                T=T,
                iterations=48,
                metric="product",
                visits=1024,
                direct=True,
            ),
        )
    for n, h, cap in ((6, 0.12, 8), (6, 0.08, 8)):
        yield (
            f"fullproof_{n}_{h}",
            replace(
                BASE,
                n=n,
                cap=cap,
                work=16,
                h=h,
                T=8,
                certificate_order=4,
                certificate_work=8,
                target=0.001,
                arithmetic="outward",
            ),
        )
    for n, h in ((14, 0.22), (14, 0.14), (16, 0.22)):
        yield (
            f"frontier_{n}_{h}",
            replace(BASE, n=n, cap=32, work=48, T=8, h=h, iterations=48),
        )
    for n in (4, 6):
        yield (
            f"proof_{n}",
            replace(
                BASE,
                n=n,
                cap=4 if n == 4 else 8,
                work=8,
                h=0.075,
                T=0.5,
                certificate_order=4,
                certificate_work=8,
                target=0.001,
                arithmetic="outward",
            ),
        )
    for n in (6, 8, 12):
        for rate in (0.15, 0.44, 0.8):
            for h in (0.16, 0.08):
                yield (
                    f"path_{n}_{rate}_{h}",
                    replace(
                        BASE,
                        n=n,
                        alpha=rate,
                        h=h,
                        cap=8 if n < 12 else 12,
                        work=16 if n < 12 else 24,
                    ),
                )
    for n, cap, work in ((8, 16, 24), (10, 32, 40), (12, 32, 40)):
        for h in (0.14, 0.09):
            yield (
                f"accuracy_{n}_{h}",
                replace(BASE, n=n, cap=cap, work=work, T=8, h=h, iterations=48),
            )
    for h in (0.16, 0.10):
        yield (
            f"certified8_{h}",
            replace(
                BASE,
                n=8,
                cap=16,
                work=24,
                T=8,
                h=h,
                certificate_order=7,
                certificate_work=24,
                target=0.001,
            ),
        )
    for n in (8, 12):
        for cap in (4, 16):
            yield (
                f"bond_{n}_{cap}",
                replace(BASE, n=n, cap=cap, work=2 * cap, T=2, h=0.12),
            )
    for n in (8, 16, 32, 64, 96):
        yield (
            f"scale_{n}",
            replace(
                BASE,
                n=n,
                cap=4,
                work=8,
                T=0.02,
                h=0.01,
                order=2,
                iterations=8,
                certificate_order=4,
                certificate_work=10,
            ),
        )
    for n in (16, 32, 64):
        yield (
            f"large_{n}",
            replace(BASE, n=n, cap=4, work=6, T=8, h=0.24, order=2, iterations=4),
        )
    for h in (0.12, 0.06):
        yield (
            f"cert_6_{h}",
            replace(
                BASE,
                n=6,
                h=h,
                T=2,
                certificate_order=6,
                certificate_work=16,
                target=0.001,
            ),
        )
    for n in (12, 32, 64):
        yield (
            f"strict_{n}",
            replace(
                BASE,
                n=n,
                cap=4,
                work=8,
                T=0.02,
                h=0.01,
                iterations=8,
                certificate_order=4,
                certificate_work=12,
                target=0.001,
            ),
        )
    for tag, changes in (
        ("identity_cold", dict(warm=False)),
        ("identity_warm", {}),
        ("product", dict(metric="product")),
        ("two_iters", dict(iterations=2)),
        ("midpoint", dict(order=2)),
        ("small_state", dict(cap=4)),
        ("thin_work", dict(work=8)),
    ):
        cfg = replace(BASE, T=8, h=0.1, certificate_order=5, certificate_work=12)
        yield "minimum_" + tag, replace(cfg, **changes)
    for name, cfg in (
        ("standard", {}),
        ("precondition", dict(metric="product")),
        ("cold", dict(warm=False)),
        ("two_iters", dict(iterations=2)),
        ("midpoint", dict(order=2)),
        ("narrow_work", dict(work=8)),
        ("certificate", dict(certificate_order=6, certificate_work=16)),
    ):
        yield "ablate_" + name, replace(BASE, n=8, T=2, cap=8, h=0.14, **cfg)


def run(item):
    name, c = item
    path = OUT / ("ring_" + name + ".json.gz")
    if path.exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    xs = []
    times = []
    records = []
    # Only the offline study retains roots for rescoring; the streaming production API does not.
    for t, x, r in evolve(c, TIMES):
        records.append(r)
        if r["accepted"]:
            times.append(t)
            xs.append(x)
    elapsed = perf_counter() - start
    scoring = perf_counter()
    scores = []
    archive = {}
    ref = references(c.n, c.alpha, "uniform", times) if c.n <= 16 else None
    for j, (t, x) in enumerate(zip(times, xs)):
        row = dict(t=t, bond=x.bond)
        if ref is not None:
            p = next(ref)
            star = np.sqrt(np.maximum(0.0, p))
            vec = vector(x)
            e = float(np.linalg.norm(vec - star))
            row.update(error=e, negative=float(np.linalg.norm(np.minimum(vec, 0.0))))
            if t in TIMES or j == len(xs) - 1:
                E = max(
                    np.linalg.norm(
                        np.linalg.svd(star.reshape(2**i, -1), compute_uv=False)[
                            x.bond :
                        ]
                    )
                    for i in range(1, c.n // 2 + 1)
                )
                best, _, _ = parity_round(star, c.n, x.bond)
                row.update(
                    schmidt_floor=float(E), ttsvd=float(np.linalg.norm(star - best))
                )
        if t in TIMES or j == len(xs) - 1:
            row["translation_lower"] = translation_lower(x)
        scores.append(row)
        if j == len(xs) - 1:
            archive["x"], archive["q"] = pack(x)
            archive["t"] = t
    accepted = [r for r in records if r["accepted"] and r["kind"] == "smooth"]
    stages = [s for r in records for s in r.get("stages", [])]
    final = scores[-1]
    bounds = [r["signed_upper"] for r in accepted if "signed_upper" in r]
    summary = dict(
        case=name,
        n=c.n,
        alpha=c.alpha,
        h=c.h,
        T=c.T,
        cap=c.cap,
        work=c.work,
        completed=times[-1] == c.T,
        reached=times[-1],
        steps=len(accepted),
        rejected=sum(not r["accepted"] for r in records),
        peak=max((s["error"] for s in scores if "error" in s), default=None),
        endpoint=final.get("error"),
        peak_upper=max(bounds, default=None),
        translation_lower=final["translation_lower"],
        floor=final.get("schmidt_floor"),
        ttsvd=final.get("ttsvd"),
        state_bond=max(x.bond for x in xs),
        dimension=max((s["dimension"] for s in stages), default=0),
        peak_bond=max((s["peak_bond"] for s in stages), default=0),
        force_seconds=sum(r.get("force_seconds", 0.0) for r in records),
        seconds=elapsed,
        offline_seconds=perf_counter() - scoring,
        matvecs=sum(s["matvecs"] for s in stages),
        fallback_stages=sum(s["solver"] == "lsmr" for s in stages),
    )
    if bounds and ref is not None:
        for score, r in zip(scores[1:], accepted):
            if score["error"] > r["signed_upper"] + 2e-11:
                raise ArithmeticError("Signed observer above endpoint certificate")
    np.savez_compressed(path.with_name("ring_" + name + ".npz"), **archive)
    with gzip.open(path, "wt") as f:
        json.dump(
            dict(config=asdict(c), summary=summary, records=records, scores=scores),
            f,
            allow_nan=False,
            separators=(",", ":"),
        )
    print(
        name,
        summary["reached"],
        summary["peak"],
        summary["peak_upper"],
        round(elapsed, 2),
        flush=True,
    )


def collect():
    rows = []
    for f in sorted(OUT.glob("ring_*.json.gz")):
        with gzip.open(f, "rt") as stream:
            row = json.load(stream)
            if "summary" in row:
                rows.append(row["summary"])
    with (OUT / "ring_summary.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="*")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect()
    else:
        selected = [
            pair
            for pair in cases()
            if not args.groups or any(pair[0].startswith(g) for g in args.groups)
        ]
        if args.jobs == 1:
            for pair in selected:
                run(pair)
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(run, selected))
