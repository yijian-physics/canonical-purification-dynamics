"""Run S120 comparisons in separate single-threaded processes, then score offline."""

import argparse
import csv
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import matrix, tn
from .spin_evolution import Config, OBS, evolve
from ..vacuum_spatial_tdvp.observers import score, _dense_root
from ..vacuum_spatial_tdvp.control import Chart, interleave
from ..coherent import centered_cmis
from ..vacuum_spatial_tdvp.spin_balance import relative_diagonal

OUT = Path(__file__).with_name("results") / "spin"
ARMS = ("S-PCG", "S-II-P")


def name(cfg):
    key = hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[
        :9
    ]
    return f"{cfg.arm}_{cfg.policy}_n{cfg.n}_c{cfg.cap}_m{cfg.mesh:g}_t{cfg.target:g}_r{cfg.rep}_{key}"


def score_states(states, cfg):
    records = []
    for t, x in states.items():
        clock = perf_counter()
        ind = score("s120", t, x, basis="x")
        r = dict(
            t=t,
            lower=ind["signed_lower"],
            upper=ind["signed_upper"],
            exact=ind["signed_actual"],
            method=ind["method"],
            bond=x.bond_dimension(),
            norm_error=abs(1 - tn.norm(x)),
        )
        # Observers run after the integrator returns; expensive cut spectra use checkpoints.
        if cfg.n <= 8:
            a = matrix(x)
            y = (
                _dense_root("s120", cfg.n, t)
                if t > 0
                else np.full_like(a, 2.0 ** (-cfg.n))
            )
            rho = a @ a
            physical = y @ y
            r.update(
                negative=float(
                    np.linalg.norm(
                        np.minimum(0, np.linalg.eigvalsh((a + a.conj().T) / 2))
                    )
                ),
                density_fro=float(np.linalg.norm(rho - physical)),
                antihermitian=float(np.linalg.norm(a - a.conj().T)),
                diagonal_error=float(
                    np.linalg.norm(np.diag(rho) - 2.0 ** (-cfg.n))
                    * 2.0 ** (0.5 * cfg.n)
                ),
            )
            if t in OBS or t == cfg.target or t == cfg.opening:
                v = interleave(y, cfg.n)
                r["rank_floor"] = float(
                    max(
                        np.linalg.norm(
                            np.linalg.svd(v.reshape(4**j, -1), compute_uv=False)[
                                x.bond_dimension() :
                            ]
                        )
                        for j in range(1, cfg.n)
                    )
                )
                best = Chart.retract(y, cfg.n, x.bond_dimension())
                r["ttsvd"] = float(np.linalg.norm(best.matrix() - y))
                if cfg.n >= 4:
                    ref = centered_cmis(physical, cfg.n)
                    trial = centered_cmis(rho, cfg.n)
                    r["cmi_error"] = (
                        max(abs(trial[k] - ref[k]) for k in trial) if ref else 0.0
                    )
        else:
            if t > 0 and t <= 0.5:
                from ..vacuum_spatial_tdvp.observer_connected import (
                    local_fidelity_lower,
                )

                bound, _ = local_fidelity_lower(x, t)
                r["lower"] = max(r["lower"], bound)
            r["diagonal_error"] = float(
                tn.norm(relative_diagonal(x)) / 2.0 ** (0.5 * cfg.n)
            )
        r["scoring_seconds"] = perf_counter() - clock
        records.append(r)
    return records


def run(cfg):
    tag = name(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    casepath = OUT / (tag + ".json.gz")
    start = perf_counter()
    states, rows, status = evolve(cfg)
    elapsed = perf_counter() - start
    peakrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024.0
    )
    st = perf_counter()
    scores = score_states(states, cfg)
    scoret = perf_counter() - st
    steps = [r for r in rows if r["kind"] == "tdvp"]
    stages = [s for r in rows for s in r.get("stages", [])]
    peak = max(scores, key=lambda s: s["upper"])
    end = scores[-1]
    header = dict(
        case=tag,
        arm=cfg.arm,
        policy=cfg.policy,
        n=cfg.n,
        cap=cfg.cap,
        work=cfg.work,
        mesh=cfg.mesh,
        target=cfg.target,
        reached=end["t"],
        status=status,
        peak_lower=max(s["lower"] for s in scores),
        peak_upper=peak["upper"],
        peak_time=peak["t"],
        end_lower=end["lower"],
        end_upper=end["upper"],
        early_peak_upper=max(r["upper"] for r in scores if r["t"] <= 1),
        opening_upper=scores[1]["upper"] if len(scores) > 1 else None,
        evolution_seconds=elapsed,
        scoring_seconds=scoret,
        rss_mib=peakrss,
        steps=len(steps),
        matvecs=sum(s["matvecs"] for s in stages),
        bond=max(r["bond"] for r in rows if "bond" in r),
        force_work_peak=max((s["work_bond"] for s in stages), default=0),
        precompression_bond=max((s["precompression_bond"] for s in stages), default=0),
        force_seconds=sum(s["seconds"] + s["source_seconds"] for s in stages),
        max_full_defect=max((s["full_residual"] for s in stages), default=0.0),
        max_projected_defect=max(
            (s["projected_residual"] for s in stages), default=0.0
        ),
        rep=cfg.rep,
        metric=cfg.metric,
        strict=cfg.strict,
        certificate_upper=max(
            (s.get("upper", 0.0) for s in rows if s["kind"] in ("opening", "tdvp")),
            default=0.0,
        ),
        certificate_seconds=sum(s.get("certificate_seconds", 0.0) for s in rows),
        rejected=sum(s["kind"].startswith("rejected") for s in rows),
        witness=cfg.witness,
        witness_fits=sum(s.get("witness_fits", 0) for s in rows),
        witness_seconds=sum(s.get("witness_seconds", 0.0) for s in rows),
        every_step=cfg.every,
        peak_scope="accepted steps" if cfg.every else "observation grid",
    )
    payload = dict(config=asdict(cfg), summary=header, rows=rows, scores=scores)
    tmp = casepath.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as stream:
        json.dump(payload, stream, allow_nan=False, default=lambda x: x.item())
    tmp.replace(casepath)
    if cfg.rep == 0 and (
        cfg.policy in ("matched", "selected", "strict", "adaptive", "heldout")
        or cfg.n <= 4
    ):
        arrays = {}
        subset = {
            t: x
            for t, x in states.items()
            if t in OBS or t in (0.0, cfg.opening, end["t"], peak["t"])
        }
        for i, x in enumerate(subset.values()):
            arrays.update({f"r{i}_{j}": core for j, core in enumerate(x.tensors)})
        np.savez_compressed(OUT / (tag + ".npz"), times=list(subset), n=cfg.n, **arrays)
    print(tag, status, end["t"], peak["upper"], elapsed, flush=True)
    return header


def aggregate():
    entries = []
    scores = []
    for file in sorted(OUT.glob("*.json.gz")):
        with gzip.open(file, "rt") as f:
            r = json.load(f)
        entries.append(r["summary"])
        scores.extend(
            dict(
                case=r["summary"]["case"],
                arm=r["config"]["arm"],
                n=r["config"]["n"],
                **x,
            )
            for x in r["scores"]
        )
    for fname, data in [("summary.csv", entries), ("scores.csv", scores)]:
        with (OUT / fname).open("w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=list(dict.fromkeys(k for row in data for k in row)),
                lineterminator="\n",
            )
            w.writeheader()
            w.writerows(data)


def groups(group):
    for arm in ARMS:
        q = Config(4, arm, 16, 16, 1.0, 0.125, iterations=24, rtol=1e-7, budget=65.0)
        if group == "pilot":
            for n, cap, work in [(2, 4, 4), (3, 4, 8), (4, 16, 16)]:
                yield replace(
                    q,
                    n=n,
                    cap=cap,
                    work=work,
                    target=0.125,
                    policy="pilot",
                    rk=2,
                    iterations=10,
                )
        if group == "train":
            for metric in ("identity", "product"):
                for mesh in (1.0, 0.5):
                    yield replace(q, mesh=mesh, metric=metric, policy="train")
        if group == "matched":
            for n, cap, work in [(3, 4, 8), (4, 16, 16), (6, 8, 24), (8, 4, 12)]:
                for mesh in (1.0, 0.5):
                    yield replace(
                        q,
                        n=n,
                        cap=cap,
                        work=work,
                        mesh=mesh,
                        target=32.0,
                        budget=100.0,
                        every=n <= 6,
                    )
        if group == "coarse":
            for n, cap, work in [
                (4, 4, 8),
                (6, 4, 12),
                (8, 4, 12),
                (12, 4, 12),
                (16, 4, 12),
                (24, 3, 8),
                (32, 3, 8),
            ]:
                yield replace(
                    q,
                    n=n,
                    cap=cap,
                    work=work,
                    target=32.0,
                    iterations=5,
                    rk=2,
                    mesh=2.0,
                    order=2,
                    shift=0.02,
                    rtol=0.001,
                    policy="scaling",
                    budget=35.0,
                    every=n <= 6,
                )
        if group == "ablation":
            for field in (
                dict(balanced=False),
                dict(assist=True),
                dict(shift=0.005),
                dict(rk=2),
                dict(adaptive=True, policy="adaptive"),
            ):
                yield replace(replace(q, policy="ablation"), **field)
        if group == "strict":
            for mode in ("none", "lazy", "active"):
                yield replace(
                    q,
                    n=3,
                    cap=4,
                    work=8,
                    mesh=0.5,
                    strict=0.001,
                    policy="strict",
                    witness=mode,
                    target=0.125,
                    budget=60.0,
                )
        if group == "hold":
            for n, cap, work in [(5, 12, 24), (6, 8, 16)]:
                yield replace(
                    q, n=n, cap=cap, work=work, mesh=0.5, policy="heldout", budget=75.0
                )
        if group == "reps":
            for rep in range(3):
                yield replace(
                    q, n=3, cap=4, work=8, target=0.125, rep=rep, policy="timing"
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "group",
        choices=(
            "pilot",
            "train",
            "matched",
            "coarse",
            "ablation",
            "strict",
            "hold",
            "reps",
            "aggregate",
            "custom",
        ),
    )
    p.add_argument("--config", help="JSON Config object for one fully specified run")
    p.add_argument("--arm", choices=ARMS)
    args = p.parse_args()
    if args.group == "aggregate":
        aggregate()
    else:
        choices = (
            [Config(**json.loads(args.config))]
            if args.group == "custom"
            else list(groups(args.group))
        )
        for cfg in choices:
            if args.arm is None or cfg.arm == args.arm:
                run(cfg)
