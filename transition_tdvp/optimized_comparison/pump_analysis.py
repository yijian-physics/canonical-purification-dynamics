"""Aggregate matched pump accuracies, constrained costs, and offline achievable TT errors."""

import csv, gzip, json
from functools import lru_cache
from statistics import median
from time import perf_counter
import numpy as np
from .pump_runs import OUT, tables
from ..vacuum_spatial_tdvp.control import Chart
from ..vacuum_spatial_tdvp.observers import _dense_root
from ..vacuum_spatial_tdvp.pump_summary import cut_spectrum
from ..coherent_long_time.pump_schmidt import cut_lower_bound


def write(path, rows):
    if rows:
        with (OUT / path).open("w", newline="") as out:
            w = csv.DictWriter(
                out,
                fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                lineterminator="\n",
            )
            w.writeheader()
            w.writerows(rows)


@lru_cache(None)
def compression(n, t, bond):
    tick = perf_counter()
    target = _dense_root("pump", n, t)
    approximation = Chart.retract(target, n, bond)
    a = approximation.matrix()
    distance = float(np.linalg.norm(a - target))
    floor = cut_lower_bound(cut_spectrum(n, t), bond) if t else 0.0
    if floor > distance + 1e-8:
        raise ArithmeticError("Schmidt floor exceeds attainable compression")
    return dict(
        single_cut_floor=floor,
        achievable_tt=distance,
        tt_bond=approximation.mpo().bond_dimension(),
        seconds=perf_counter() - tick,
    )


def main():
    tables()
    records = []
    compare = []
    runtimes = []
    classify = []
    for path in sorted(OUT.glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            entry = json.load(f)
        s = entry["summary"]
        records.append(s)
        if s["n"] <= 8:
            for v in entry["scored"]:
                if not v["grid"] or v["t"] not in (
                    0.0,
                    0.001,
                    1 / 256,
                    0.01,
                    0.125,
                    0.5,
                    1.0,
                    2.0,
                    4.0,
                    8.0,
                    16.0,
                    25.0,
                    36.0,
                    64.0,
                ):
                    continue
                compare.append(
                    dict(
                        case=s["case"],
                        group=s["group"],
                        arm=s["arm"],
                        n=s["n"],
                        t=v["t"],
                        cap=v["bond"],
                        signed_lower=v["lower"],
                        signed_upper=v["upper"],
                        **compression(s["n"], v["t"], v["bond"]),
                    )
                )
        for tol in (0.01, 0.001, 0.0001, 0.00001):
            for measure, lo, hi in (
                ("path", s["peak_lower"], s["peak_upper"]),
                ("endpoint", s["endpoint_lower"], s["endpoint_upper"]),
            ):
                label = (
                    "incomplete"
                    if not s["completed"]
                    else "observed success"
                    if hi <= tol
                    else ("measured failure" if lo == hi else "lower-bound failure")
                    if lo > tol
                    else "unresolved interval"
                )
                classify.append(
                    dict(
                        case=s["case"],
                        arm=s["arm"],
                        n=s["n"],
                        target_time=s["target_time"],
                        reached=s["reached"],
                        measure=measure,
                        tolerance=tol,
                        lower=lo,
                        upper=hi,
                        classification=label,
                        peak_type=s["peak_type"],
                    )
                )
    write("compression.csv", compare)
    write("classifications.csv", classify)
    for n, horizon, arm in sorted(
        set((x["n"], x["target_time"], x["arm"]) for x in records)
    ):
        cells = [
            x
            for x in records
            if x["n"] == n and x["target_time"] == horizon and x["arm"] == arm
        ]
        for tol in (0.01, 0.001, 0.0001, 0.00001):
            for key, kind in (("peak_upper", "path"), ("endpoint_upper", "endpoint")):
                eligible = [x for x in cells if x["completed"] and x[key] <= tol]
                best = min(eligible, key=lambda x: x["elapsed"]) if eligible else {}
                runtimes.append(
                    dict(
                        n=n,
                        target_time=horizon,
                        method=arm,
                        tolerance=tol,
                        measure=kind,
                        eligible=len(eligible),
                        attempts=len(cells),
                        completed=sum(x["completed"] for x in cells),
                        case=best.get("case"),
                        min_elapsed=best.get("elapsed"),
                        error=best.get(key),
                        root_bond=best.get("actual_state_bond"),
                        work=best.get("actual_work_bond"),
                        peak_rss_bytes=best.get("peak_rss_bytes"),
                    )
                )
    write("matched_accuracy.csv", runtimes)
    budgets = []
    for n, horizon in sorted(set((x["n"], x["target_time"]) for x in records)):
        for secs in (10, 30, 90, 240):
            for arm in ("S-PCG", "S-II-P"):
                fits = [
                    x
                    for x in records
                    if x["n"] == n
                    and x["target_time"] == horizon
                    and x["arm"] == arm
                    and x["completed"]
                    and x["elapsed"] <= secs
                    and x["peak_rss_bytes"] <= 2**30
                ]
                best = min(fits, key=lambda x: x["peak_upper"]) if fits else {}
                budgets.append(
                    dict(
                        n=n,
                        horizon=horizon,
                        seconds=secs,
                        memory_bytes=2**30,
                        arm=arm,
                        eligible=len(fits),
                        case=best.get("case"),
                        peak=best.get("peak_upper"),
                        endpoint=best.get("endpoint_upper"),
                    )
                )
    write("matched_budget.csv", budgets)
    repeats = []
    for group, n, arm in sorted(
        set(
            (r["group"], r["n"], r["arm"])
            for r in records
            if r["group"].startswith("timing")
        )
    ):
        vals = [r for r in records if (r["group"], r["n"], r["arm"]) == (group, n, arm)]
        seconds = [r["elapsed"] for r in vals]
        repeats.append(
            dict(
                group=group,
                n=n,
                arm=arm,
                repeats=len(vals),
                median_seconds=median(seconds),
                minimum_seconds=min(seconds),
                maximum_seconds=max(seconds),
                iqr=np.percentile(seconds, 75) - np.percentile(seconds, 25),
                median_process_peak_bytes=median(r["peak_rss_bytes"] for r in vals),
                max_path_upper=max(r["peak_upper"] for r in vals),
            )
        )
    write("timings.csv", repeats)


if __name__ == "__main__":
    main()
