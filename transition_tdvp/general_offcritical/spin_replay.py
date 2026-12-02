"""Replay the archived 16-site dynamics and independently refine broad signed-error intervals."""

import gzip
import json
from time import perf_counter

import numpy as np
from factor_tdvp.tangent_solver import tn
from ..coherent_long_time import tdvp
from ..offcritical_siip.spin import channel
from ..offcritical_siip.spin_score import score
from ..pump_scaling.kernels import round_root
from ..unified_siip.adaptive import Config, evolve
from .solver import SolverConfig
from .spin import Adapter
from .spin_bound import row_bound
from .spin_window_score import comparator
from .spin_study import OUT


def refine(x, t, gamma):
    width, factor_bond, work_bond = 9, 18, 16
    g = comparator(x.n, t, width, factor_bond)
    q, cut = round_root(g, work_bond)
    rho = channel(tdvp.initial(x.n), t, gamma)
    residual = row_bound(tn.add(tdvp.multiply(q, q), rho, beta=-1.0))
    distance = tn.distance(x, g)
    radius = float(np.sqrt(2 * cut + residual))
    return dict(
        width=width,
        factor_bond=factor_bond,
        work_bond=work_bond,
        point=distance,
        reference_radius=radius,
        lower=max(0.0, distance - radius),
        upper=distance + radius,
        density_trace_upper=float(residual),
        compression=cut,
    )


def run():
    with gzip.open(OUT / "window_n16.json.gz", "rt") as f:
        archived = json.load(f)
    model = Adapter(**archived["model"])
    T = archived["summary"]["T"]
    target = archived["summary"]["target"]
    settings = dict(archived["config"])
    settings["seconds"] = 200.0
    settings["solver"] = SolverConfig(**settings["solver"])
    cfg = Config(**settings)
    marks = [0.01, 0.125, 0.5, 1.0, 2.0, 4.0]
    iterator = iter(evolve(model, T, cfg, checkpoints=marks))
    records = []
    evo = scoring = 0.0
    core_snapshots = {}
    destination = OUT / "full_path_window_score.json"
    while True:
        start = perf_counter()
        try:
            t, x, receipt = next(iterator)
        except StopIteration:
            break
        evo += perf_counter() - start
        old = archived["rows"][len(records)]
        tick = perf_counter()
        record = dict(
            receipt,
            t=t,
            clock_matches=(t == old["t"] and receipt["accepted"] == old["accepted"]),
        )
        if receipt["accepted"]:
            ordinary = score(x, t, model.gamma, dense_limit=10)
            record["ordinary"] = ordinary
            record["score"] = dict(lower=ordinary["lower"], upper=ordinary["upper"])
            record["original_score_matches"] = bool(
                abs(ordinary["upper"] - old["score"]["upper"]) < 1e-10
            )
            if ordinary["upper"] > target:
                z = refine(x, t, model.gamma)
                i = len(records)
                for j, a in enumerate(x.tensors):
                    core_snapshots[f"row{i}_core{j}"] = a
                record["reference"] = z
                record["score"] = dict(
                    lower=max(ordinary["lower"], z["lower"]),
                    upper=min(ordinary["upper"], z["upper"]),
                )
            print(
                t, record["score"], record.get("reference", {}).get("point"), flush=True
            )
        scoring += perf_counter() - tick
        records.append(record)
        accepted = [r for r in records if r["accepted"]]
        last = accepted[-1]["t"]
        upper = max(r["score"]["upper"] for r in accepted)
        report = dict(
            source="window_n16",
            T=T,
            target=target,
            sites=model.n,
            reached=last,
            complete=(last == T),
            passed=bool(last == T and upper <= target),
            peak_lower=max(r["score"]["lower"] for r in accepted),
            peak_upper=upper,
            mismatched_clocks=sum(not r["clock_matches"] for r in records),
            mismatched_scores=sum(not r["original_score_matches"] for r in accepted),
            unresolved=sum(
                r["score"]["lower"] <= target < r["score"]["upper"] for r in accepted
            ),
            proven_misses=sum(r["score"]["lower"] > target for r in accepted),
            accepted_receipts=len(accepted),
            refined=sum("reference" in r for r in accepted),
            evolution_seconds=evo,
            observer_seconds=scoring,
            records=records,
        )
        tmp = destination.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(report, default=lambda z: z.item(), allow_nan=False) + "\n"
        )
        tmp.replace(destination)
    np.savez_compressed(OUT / "full_path_window_states.npz", **core_snapshots)
    print({k: v for k, v in report.items() if k != "records"}, flush=True)


def build_early_reference(t):
    start = perf_counter()
    g = comparator(16, t, 10, 22)
    q, cut = round_root(g, 20)
    rho = channel(tdvp.initial(16), t, 1.0)
    residual = row_bound(tn.add(tdvp.multiply(q, q, limit=400), rho, beta=-1.0))
    radius = float(np.sqrt(2 * cut + residual))
    np.savez_compressed(
        OUT / f"window10_t{t}.npz",
        t=t,
        cut=cut,
        density_trace_upper=residual,
        radius=radius,
        seconds=perf_counter() - start,
        **{f"core{j}": a for j, a in enumerate(q.tensors)},
    )


def reconcile_early():
    report = json.loads((OUT / "full_path_window_score.json").read_text())
    if (
        not report["complete"]
        or report["mismatched_clocks"]
        or report["mismatched_scores"]
    ):
        raise ValueError(
            "expected a complete replay with matching original clocks and first scores"
        )
    records = report["records"]
    evaluation = 0.0
    reference_cost = 0.0
    with np.load(OUT / "full_path_window_states.npz") as states:
        for i, row in enumerate(records):
            if not row["accepted"] or row["score"]["upper"] <= report["target"]:
                continue
            t = row["t"]
            with np.load(OUT / f"window10_t{t}.npz") as data:
                tick = perf_counter()
                x = tn.MPS(16, max_bond=6)
                q = tn.MPS(16, max_bond=20)
                x.tensors = [states[f"row{i}_core{j}"] for j in range(16)]
                q.tensors = [data[f"core{j}"] for j in range(16)]
                x.center = q.center = 15
                distance = float(tn.distance(x, q))
                cut = float(data["cut"])
                residual = float(data["density_trace_upper"])
                radius = cut + np.sqrt(2 * cut + residual)
                row["fine_reference"] = dict(
                    width=10,
                    factor_bond=22,
                    work_bond=20,
                    point=distance,
                    reference_radius=radius,
                    compression=cut,
                    density_trace_upper=residual,
                )
                row["score"]["lower"] = max(row["score"]["lower"], distance - radius)
                row["score"]["upper"] = min(row["score"]["upper"], distance + radius)
                reference_cost += float(data["seconds"])
                evaluation += perf_counter() - tick
    accepted = [r for r in records if r["accepted"]]
    stages = [s for r in records for s in r["stages"] if not s.get("reused")]
    report.update(
        peak_lower=max(r["score"]["lower"] for r in accepted),
        peak_upper=max(r["score"]["upper"] for r in accepted),
        terminal_upper=accepted[-1]["score"]["upper"],
        unresolved=sum(
            r["score"]["lower"] <= report["target"] < r["score"]["upper"]
            for r in accepted
        ),
        proven_misses=sum(r["score"]["lower"] > report["target"] for r in accepted),
        refined_further=sum("fine_reference" in r for r in accepted),
        fresh_forces=len(stages),
        converged=sum(s["converged"] for s in stages),
        matvecs=sum(s["matvecs"] for s in stages),
        observer_seconds=report["observer_seconds"] + reference_cost + evaluation,
    )
    report["passed"] = bool(
        report["complete"] and report["peak_upper"] <= report["target"]
    )
    (OUT / "full_path_refined.json").write_text(
        json.dumps(report, default=lambda z: z.item(), allow_nan=False) + "\n"
    )
    print({k: v for k, v in report.items() if k != "records"})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine-early", action="store_true")
    if parser.parse_args().refine_early:
        for t in (0.01, 0.02):
            build_early_reference(t)
        reconcile_early()
    else:
        run()
