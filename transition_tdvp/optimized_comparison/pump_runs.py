"""Execute paired native pump attempts, score their numerical tensors after stepping."""

import argparse, csv, gzip, json, resource, sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import matrix, mpo, tn
from .pump import Settings, evolve
from ..vacuum_spatial_tdvp.pump_spatial import moments_sweep
from ..vacuum_spatial_tdvp.observers import score, _dense_root
from ..vacuum_spatial_tdvp.pump_summary import cut_spectrum
from ..coherent_long_time.pump_schmidt import cut_lower_bound

OUT = Path(__file__).parent / "results" / "pump"
TIMES = (
    0.0,
    0.001,
    1 / 256,
    0.01,
    0.03,
    0.125,
    0.25,
    0.5,
    1.0,
    2.0,
    4.0,
    8.0,
    16.0,
    32.0,
    64.0,
    128.0,
    256.0,
    576.0,
    1024.0,
)


def name(c):
    arm = "a" if c.arm == "S-PCG" else "g"
    suffix = (
        ("_fs" if c.full_source else "")
        + ("_split" if c.split else "")
        + (
            "_" + c.chart
            if c.chart == "split"
            else "_chart"
            if c.chart == "auto"
            else ""
        )
        + (f"_rel{c.relative:g}" if c.relative != 0.22 else "")
    )
    return f"{c.group}_{arm}_n{c.n}_c{c.cap}_w{c.work}_m{c.mesh:g}_i{c.iterations}_tol{c.rtol:g}_{c.metric}_h{c.opening:g}_s{c.shift:g}_p{int(c.assisted)}_d{int(c.dark)}_o{c.order}_t{c.stop:g}_r{c.repeat}{suffix}"


def information(rho, n):
    def entropy(sites):
        a = rho.reshape((2,) * (2 * n))
        count = n
        for j in reversed(range(n)):
            if j in sites:
                continue
            a = np.trace(a, axis1=j, axis2=count + j)
            count -= 1
        w = np.linalg.eigvalsh(a.reshape(2**count, 2**count))
        w = w[w > 0]
        return float(-sum(w * np.log(w)))

    a, b, c = {0}, set(range(1, n - 1)), {n - 1}
    return entropy(a | b) + entropy(b | c) - entropy(b) - entropy(a | b | c)


def assess(t, x, is_grid):
    diagnostic = score("pump", t, x, pump_cap=96)
    record = dict(
        t=t,
        lower=float(diagnostic["signed_lower"]),
        upper=float(diagnostic["signed_upper"]),
        bond=x.bond_dimension(),
        grid=is_grid,
    )
    if is_grid:
        c, _ = moments_sweep(x)
        dark = (-1.0) ** np.arange(x.n) / np.sqrt(x.n)
        record.update(
            dark_probability=float(dark @ c @ dark),
            norm=tn.norm(x),
            antihermitian=0.5 * tn.distance(x, mpo.adjoint(x)),
            rank_floor=cut_lower_bound(cut_spectrum(x.n, t), x.bond_dimension())
            if t
            else 0.0,
        )
        if x.n <= 8:
            a = matrix(x)
            eigenvalues = np.linalg.eigvalsh((a + a.conj().T) / 2)
            target = _dense_root("pump", x.n, t)
            rho = a @ a
            record.update(
                negative_fro=float(np.linalg.norm(np.minimum(eigenvalues, 0))),
                density_fro=float(np.linalg.norm(rho - target @ target)),
            )
            if x.n <= 6 and t in (0.125, 1.0, 16.0):
                record.update(
                    cmi_numeric=information(rho, x.n),
                    cmi_exact=information(target @ target, x.n),
                )
    return record


def defect_summary(stages):
    bounds = []
    for stage in stages:
        f = stage["force"]
        radius = stage["source_fro_radius"]
        denominator = f["source_norm"] - radius
        if denominator > 0:
            bounds.append((f["full_residual"] + radius) / denominator)
    unresolved = len(stages) - len(bounds)
    maximum = max(bounds, default=None)
    return dict(
        max_full_relative_upper=maximum if not unresolved else None,
        max_finite_full_relative_upper=maximum,
        unresolved_relative_stages=unresolved,
        max_applied_shift=max((v["force"]["shift"] for v in stages), default=None),
        curvature_failures=sum(v["force"]["curvature_failure"] for v in stages),
    )


def execute(c, resume=None):
    OUT.mkdir(exist_ok=True, parents=True)
    case = name(c)
    journals = []
    snapshots = []
    saved = {}
    failure = None
    stages = 0
    clock = sorted(
        {0.0, c.opening, c.stop, *[t for t in TIMES if c.opening < t < c.stop]}
    )
    prior_rows = []
    resume_state = None
    prior_seconds = 0.0
    prior_reference = 0.0
    parent = None
    prior_peak_rss = 0
    prior_evolution_rss = 0
    if resume is not None:
        import hashlib

        source = OUT / (resume + ".json.gz")
        with gzip.open(source, "rt") as stream:
            old = json.load(stream)
        first = Settings(**old["settings"])
        if (
            not first.assisted
            or old["summary"]["completed"]
            or replace(first, budget=c.budget, group=c.group) != c
        ):
            raise ValueError("checkpoint incompatible with continuation")
        parent = dict(
            case=resume, sha256=hashlib.sha256(source.read_bytes()).hexdigest()
        )
        journals = old["journal"]
        prior_rows = old["scored"]
        prior_peak_rss = old["summary"]["peak_rss_bytes"]
        prior_evolution_rss = old["summary"].get("evolution_rss_bytes")
        prior_seconds = old["summary"]["elapsed"]
        prior_reference = old["summary"]["scoring_seconds"]
        stages = sum(len(e["stages"]) for e in journals)
        with np.load(OUT / (resume + ".npz")) as arc:
            for k, t in enumerate(arc["times"]):
                x = tn.MPS(c.n)
                x.tensors = [arc[f"x{k}_{j}"] for j in range(c.n)]
                x.center = c.n - 1
                x.max_bond = x.bond_dimension()
                saved[float(t)] = x
        t = max(saved)
        last = t, saved[t]
        resume_state = t, saved[t], journals[-1]["cap"], journals[-1]["step"]
    start = perf_counter()
    try:
        for t, x, report in evolve(c, clock, resume=resume_state):
            report["elapsed"] += prior_seconds
            journals.append(dict(t=t, **report))
            stages += len(report["stages"])
            if c.n <= 6 or t in clock:
                snapshots.append((t, x))
            if t in (0.0, c.opening, 0.125, 1.0, c.stop):
                saved[t] = x
            last = t, x
    except (TimeoutError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        failure = type(exc).__name__ + ": " + str(exc)
    elapsed = perf_counter() - start
    evolution_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    if not journals:
        raise RuntimeError(f"pump attempt before vacuum: {failure}")
    if (snapshots and snapshots[-1][0] != last[0]) or (
        not snapshots and not prior_rows
    ):
        snapshots.append(last)
    saved[last[0]] = last[1]
    scored = prior_rows + [
        assess(t, x, t in clock or t == last[0]) for t, x in snapshots
    ]
    peak = max(scored, key=lambda row: row["upper"])
    flat = [v for entry in journals for v in entry["stages"]]

    def fs(k):
        return [v["force"][k] for v in flat]

    def largest(vals):
        return max(vals, default=0)

    info = dict(
        model="pump",
        method=c.arm,
        arm=c.arm,
        n=c.n,
        state_cap=c.cap,
        work_cap=c.work,
        mesh=c.mesh,
        group=c.group,
        repeat=c.repeat,
        split=c.split,
        chart=c.chart,
        full_source=c.full_source,
        relative=c.relative,
        iterations=c.iterations,
        rtol=c.rtol,
        metric=c.metric,
        assisted=c.assisted,
        order=c.order,
        sign_gate=c.sign_gate,
        positive_shift=c.positive_shift,
        max_dt=c.max_dt,
        dark=c.dark,
        opening=c.opening,
        shift=c.shift,
        trust=c.trust,
        target_time=c.stop,
        reached=last[0],
        peak_lower=max(v["lower"] for v in scored),
        peak_upper=peak["upper"],
        peak_time=peak["t"],
        endpoint_lower=scored[-1]["lower"],
        endpoint_upper=scored[-1]["upper"],
        opening_error_upper=scored[1]["upper"] if len(scored) > 1 else None,
        steps=journals[-1]["step"],
        elapsed=prior_seconds + elapsed,
        evolution_rss_bytes=(
            max(prior_evolution_rss, evolution_rss)
            if prior_evolution_rss is not None
            else None
        ),
        peak_rss_bytes=max(
            prior_peak_rss,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
        ),
        completed=failure is None and last[0] == c.stop,
        failure=failure,
        scoring_seconds=prior_reference + perf_counter() - start - elapsed,
        case=case,
        peak_type=("accepted steps" if c.n <= 6 else "checkpoints"),
        stages=stages,
        actual_state_bond=largest(row["bond"] for row in scored),
        actual_work_bond=largest(fs("work_bond")),
        precompression_bond=largest(
            max(v["source_precompression_bond"], v["force"]["precompression_bond"])
            for v in flat
        ),
        **defect_summary(flat),
        source_radius_max=largest(v["source_fro_radius"] for v in flat),
        inexact_stages=sum(m != "resolved" for m in fs("status")),
        solver_iterations=sum(fs("iterations")),
        matvecs=sum(fs("matvecs")),
        positive_stages=sum(fs("positive_range")),
        witness_bond=0,
    )
    arrays = {}
    for k, (t, x) in enumerate(sorted(saved.items())):
        arrays.update({f"x{k}_{i}": b for i, b in enumerate(x.tensors)})
    np.savez_compressed(OUT / (case + ".npz"), times=sorted(saved), **arrays)
    with gzip.open(OUT / (case + ".json.gz"), "wt") as stream:
        json.dump(
            dict(
                settings=asdict(c),
                parent=parent,
                summary=info,
                scored=scored,
                journal=journals,
            ),
            stream,
            allow_nan=False,
            separators=(",", ":"),
        )
    print(
        case,
        info["reached"],
        "peak",
        info["peak_upper"],
        "end",
        info["endpoint_upper"],
        "sec",
        round(elapsed, 2),
        failure,
        flush=True,
    )


def tables():
    summary = []
    scores = []
    for f in sorted(OUT.glob("*.json.gz")):
        with gzip.open(f, "rt") as stream:
            run = json.load(stream)
        summary.append(run["summary"])
        scores.extend(
            dict(
                case=run["summary"]["case"],
                method=run["summary"]["method"],
                n=run["summary"]["n"],
                **v,
            )
            for v in run["scored"]
        )
    for path, table in (("summary.csv", summary), ("checkpoints.csv", scores)):
        if not table:
            continue
        with (OUT / path).open("w", newline="") as out:
            writer = csv.DictWriter(
                out,
                fieldnames=list(dict.fromkeys(k for r in table for k in r)),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(table)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume")
    p.add_argument("--tables", action="store_true")
    p.add_argument("--arm", choices=("S-PCG", "S-II-P"), default="S-PCG")
    for key in ("n", "cap", "work", "iterations", "order", "repeat", "bond_min"):
        p.add_argument(
            "--" + key.replace("_", "-"), type=int, default=getattr(Settings(), key)
        )
    for key in (
        "mesh",
        "stop",
        "rtol",
        "shift",
        "trust",
        "max_dt",
        "opening",
        "budget",
        "relative",
    ):
        p.add_argument(
            "--" + key.replace("_", "-"), type=float, default=getattr(Settings(), key)
        )
    p.add_argument(
        "--metric",
        choices=("identity", "product", "jacobi", "local-spectrum", "pair"),
        default="product",
    )
    p.add_argument("--group", default="matched")
    p.add_argument("--full-source", action="store_true")
    p.add_argument("--split", action="store_true")
    p.add_argument("--chart", choices=("native", "auto", "split"), default="native")
    p.add_argument("--no-predictor", action="store_true")
    p.add_argument("--no-dark", action="store_true")
    p.add_argument("--sign-gate", action="store_true")
    p.add_argument("--positive-shift", action="store_true")
    a = vars(p.parse_args())
    if a.pop("tables"):
        tables()
        return
    a["assisted"] = not a.pop("no_predictor")
    a["dark"] = not a.pop("no_dark")
    resume = a.pop("resume")
    execute(Settings(**a), resume)


if __name__ == "__main__":
    main()
