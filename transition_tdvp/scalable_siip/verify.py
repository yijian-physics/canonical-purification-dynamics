"""Reconcile published S-II-P journals and independent signed-root checks, read-only.

Run with python -m transition_tdvp.scalable_siip.verify. Only the final verification
receipt is written. Dense replay here is offline. No reference enters a force solve.
"""

import csv
import gzip
import json
from collections import Counter
from decimal import Decimal
from math import hypot, isclose, isfinite
from pathlib import Path
from statistics import median

import numpy as np
from factor_tdvp.tangent_solver import tn

from . import analysis
from .pump_study import diagnostics

OUT = Path(__file__).parent / "results"
MODELS = ("ring", "pump", "spin")
# Independent eigensolvers, TT roundoff and signed distances near zero can differ.
SCORE_ATOL = 3e-9
ARITH_ATOL = 3e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def near(a, b, label, tol=ARITH_ATOL):
    require(isclose(a, b, rel_tol=2e-12, abs_tol=tol), (label, a, b))


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def keyed(rows, key):
    out = {r[key]: r for r in rows}
    require(len(out) == len(rows) and out, ("empty table or duplicate key", key))
    return out


def covers(actual, expected, label):
    require(set(actual) == set(expected), (label, set(actual) ^ set(expected)))


def fields(row, source, label):
    for k, v in source.items():
        if k not in row:
            continue
        if isinstance(v, bool) or v is None or isinstance(v, str):
            require(row[k] == ("" if v is None else str(v)), (label, k))
        else:
            near(float(row[k]), v, (label, k))


def clock(times, end, label):
    require(times and times[0] == 0 and times[-1] == end, (label, "endpoints"))
    require(all(b > a for a, b in zip(times, times[1:])), (label, "clock"))


def interval(lo, hi, label):
    require(isfinite(hi) and 0 <= lo <= hi, (label, "interval", lo, hi))


def pump_journals():
    summaries = keyed(table(OUT / "pump_summary.csv"), "case")
    certificates = keyed(table(OUT / "pump_certification.csv"), "case")
    c = Counter()
    compression = {
        (r["case"], float(r["t"])): r for r in table(OUT / "pump_compression.csv")
    }
    measured = set()
    practical, guarded = set(), set()
    for path in sorted(OUT.glob("pump_*.json.gz")):
        q = read(path)
        s, rows = q["summary"], q["path"]
        name, cfg = s["case"], s["settings"]
        if "target" in s:
            guarded.add(name)
            accepted = [r for r in rows if r["accepted"]]
            clock([r["t"] for r in accepted], s["reached"], name)
            t = ledger = 0.0
            for r in rows[1:]:
                near(ledger, r["before_ledger"], (name, "rollback"))
                near(ledger + r["increment"], r["cumulative_increment"], name)
                near(
                    r["signed_upper"],
                    r["cumulative_increment"]
                    + r["witness_distance"]
                    + r["witness_discard"],
                    (name, "witness bound"),
                )
                require(
                    r["accepted"] == (r["signed_upper"] <= s["target"]),
                    (name, "decision"),
                )
                require(r["trial_t"] > t, (name, "trial"))
                if r["accepted"]:
                    t, ledger = r["trial_t"], r["cumulative_increment"]
                require(r["t"] == t, (name, "commit"))
                if "independent_lower" in r:
                    interval(r["independent_lower"], r["independent_upper"], name)
                    require(
                        r["independent_lower"] <= r["signed_upper"] + SCORE_ATOL,
                        (name, "independent lower exceeds gate"),
                    )
                    c["gate_independent_comparisons"] += 1
            require(s["complete"] == (s["stop"] == s["reached"]), name)
            require(
                len(accepted) - 1 == s["accepted"]
                and len(rows) - len(accepted) == s["rejected"],
                name,
            )
            near(max(r["signed_upper"] for r in accepted), s["max_bound"], name)
            fields(
                certificates[name],
                {
                    **s,
                    "peak_bound": s["max_bound"],
                    "chi": cfg["cap"],
                    "threshold": s["target"],
                },
                name,
            )
            c.update(
                gated_cases=1,
                gated_complete=int(s["complete"]),
                rejected_trials=s["rejected"],
            )
            continue
        practical.add(name)
        clock([r["t"] for r in rows], s["reached"], name)
        require(rows[0]["kind"] == "vacuum" and rows[0]["bond"] == 1, name)
        require(
            rows[1]["kind"] == "opening"
            and all(r["kind"] == "smooth" for r in rows[2:]),
            name,
        )
        require(all(1 <= r["bond"] <= cfg["cap"] for r in rows), (name, "state cap"))
        scored = [r for r in rows if "signed_upper" in r]
        for r in scored:
            interval(r["signed_lower"], r["signed_upper"], name)
            if "cut_floor" in r:
                key = name, r["t"]
                fields(compression[key], {**r, "rank_floor": r["cut_floor"]}, key)
                measured.add(key)
        for edge in ("lower", "upper"):
            k = "signed_" + edge
            near(s["peak_" + edge], max(r[k] for r in scored), name)
            near(s["endpoint_" + edge], rows[-1][k], name)
        stages = [st for r in rows for st in r["stages"]]
        for st in stages:
            require(
                0 < st["dimension"] <= 16 * cfg["n"] * cfg["cap"] ** 2,
                (name, "coordinates"),
            )
            require(
                0 <= st["iterations"] <= cfg["iterations"]
                and st["matvecs"] >= st["iterations"]
                and st["stored_force_bond"] <= cfg["work"],
                (name, "force budget"),
            )
            require(
                all(
                    isfinite(st[k]) and st[k] >= 0
                    for k in (
                        "initial_residual",
                        "stored_residual",
                        "krylov_residual",
                        "projected_rhs",
                    )
                ),
                (name, "force residuals"),
            )
        fields(
            summaries[name],
            {
                **s,
                "stages": len(stages),
                "matvecs": sum(st["matvecs"] for st in stages),
                "steps": len(rows) - 2,
                "complete": s["reached"] == s["requested"],
            },
            name,
        )
        c.update(
            practical_cases=1,
            practical_complete=int(s["reached"] == s["requested"]),
            smooth_stages=len(stages),
            scored_roots=len(scored),
        )
    covers(compression, measured, "pump compression table")
    covers(summaries, practical, "pump practical journals")
    covers(certificates, guarded, "pump witness journals")
    # Reopen actual numerical root tensors and run the independent signed observer.
    replay = {
        (r["case"], r["t"]): r
        for r in json.loads((OUT / "pump_replay.json").read_text())
    }
    seen = set()
    worst = 0.0
    for p in sorted(OUT.glob("pump_replay_*.npz")):
        name = p.stem[len("pump_replay_") :]
        history = {r["t"]: r for r in read(OUT / ("pump_" + name + ".json.gz"))["path"]}
        with np.load(p) as a:
            for i, t in enumerate(a["times"]):
                row = history[t]
                x = tn.MPS(int(a["n"]), max_bond=row["bond"])
                x.tensors = [a[f"x{i}_{j}"] for j in range(x.n)]
                require(
                    x.bond_dimension() == replay[name, t]["bond"] == row["bond"],
                    (name, t),
                )
                near(tn.norm(x), 1.0, (name, t, "norm"), SCORE_ATOL)
                signed = diagnostics(x, float(t), False)
                delta = max(
                    abs(signed[k] - row[k]) for k in ("signed_upper", "signed_lower")
                )
                require(
                    delta <= SCORE_ATOL
                    and replay[name, t]["max_score_discrepancy"] <= SCORE_ATOL,
                    (name, t, "signed replay", delta),
                )
                seen.add((name, t))
                worst = max(worst, delta)
    covers(replay, seen, "pump replay")
    return dict(**c, replayed_roots=len(seen), max_replay_difference=worst)


def guarded_paths():
    summaries = keyed(table(OUT / "guard_summary.csv"), "tag")
    c = Counter()
    cases = set()
    worst = 0.0
    for p in sorted((OUT / "guard").glob("*.json.gz")):
        q = read(p)
        s, cfg, rows = q["summary"], q["control"], q["steps"]
        name = s["tag"]
        cases.add(name)
        fields(summaries[name], s, name)
        accepted = [r for r in rows if r["accepted"]]
        clock([r["t"] for r in accepted], s["reached"], name)
        require(s["complete"] == (s["T"] == s["reached"]), name)
        require(
            s["accepted"] == len(accepted) - 1
            and s["rejected"] == len(rows) - len(accepted),
            name,
        )
        t = peak = 0.0
        for r in rows[1:]:
            if "upper" in r:
                interval(r["lower"], r["upper"], name)
                bound = r["linear_segment"] if cfg["continuous"] else r["upper"]
                require(r["accepted"] == (bound <= cfg["target"]), (name, "decision"))
                require(
                    all(z["space"] <= max(cfg["blocks"]) for z in r["checks"]),
                    (name, "block budget"),
                )
                if r["accepted"]:
                    t, peak = r["proposed"], max(peak, bound)
                near(r["peak"], peak, (name, "running bound"))
            require(r["t"] == t, (name, "rollback"))
        near(peak, s["accepted_bound"], name)
        used = [z for r in accepted for z in r.get("checks", ())]
        fields(
            summaries[name],
            {
                "largest_block": max((z["space"] for z in used), default=0),
                "largest_selected": max(
                    (z.get("selected_count", z["space"]) for z in used), default=0
                ),
                "ever_full_coverage": any(z.get("full_coverage", False) for z in used),
            },
            name,
        )
        offline = q["offline"]
        if s["n"] <= 8:
            require(
                [d["t"] for d in offline] == [r["t"] for r in accepted],
                (name, "offline clock"),
            )
        for d, r in zip(offline, accepted):
            gap = d["error"] - r["upper"]
            require(
                0 <= d["error"] and gap <= SCORE_ATOL, (name, "offline vs bound", gap)
            )
            worst = max(worst, gap)
        c.update(
            cases=1,
            complete=int(s["complete"]),
            offline_scores=len(offline),
            accepted_steps=s["accepted"],
            rejections=s["rejected"],
        )
    covers(cases, summaries, "cross-model guard summary")
    return dict(**c, max_offline_excess_over_endpoint_bound=worst)


def model_receipts():
    ring_counts, spin_counts = Counter(), Counter()
    ring_csv = keyed(table(OUT / "ring_summary.csv"), "case")
    spin_csv = keyed(table(OUT / "spin" / "summary.csv"), "tag")
    spin_gates = keyed(table(OUT / "spin" / "partial_guards.csv"), "tag")
    for p in sorted(OUT.glob("ring_*.json.gz")):
        q = read(p)
        s, rows, scores = q["summary"], q["records"], q["scores"]
        fields(ring_csv.pop(s["case"]), s, s["case"])
        accepted = [r for r in rows if r["accepted"]]
        clock([r["t"] for r in scores], s["reached"], p.name)
        require(len(accepted) == len(scores) == s["steps"] + 1, p.name)
        for a, r in zip(accepted, scores):
            if "error" in r and a.get("signed_upper") is not None:
                require(r["error"] <= a["signed_upper"] + SCORE_ATOL, p.name)
            if "outward_decimal" in a:
                require(Decimal(a["outward_decimal"]) >= 0, p.name)
                ring_counts["outward_endpoints"] += 1
        require(p.with_name("ring_" + s["case"] + ".npz").is_file(), p.name)
        ring_counts.update(
            cases=1,
            completed=int(s["completed"]),
            accepted_steps=s["steps"],
            force_stages=sum(len(r.get("stages", ())) for r in rows),
            independent_full_endpoints=int(s["n"] <= 16),
        )
    ring = json.loads((OUT / "ring_verification.json").read_text())
    for k, v in ring_counts.items():
        require(v == ring[k], ("ring verifier stale", k, v, ring[k]))
    require(ring["worst_full_replay_difference"] <= SCORE_ATOL, "ring offline replay")

    base = OUT / "spin"
    for p in sorted([*base.glob("*.json.gz"), *base.glob("*.guard.gz")]):
        q = read(p)
        s, rows = q["summary"], q["rows"]
        name = s["tag"]
        accepted = [r for r in rows if r.get("accepted", True)]
        times = [r["t"] for r in accepted]
        clock(times, s["reached"], name)
        guard = p.name.endswith(".guard.gz")
        fields((spin_gates if guard else spin_csv).pop(name), s, name)
        if guard:
            require(all(r["upper"] <= s["target"] for r in accepted), name)
            near(s["peak"], max(r.get("peak", 0) for r in rows), name)
            spin_counts["partial_guard_cases"] += 1
        else:
            for r in rows:
                if "score" in r:
                    interval(r["score"]["lower"], r["score"]["upper"], name)
            st = [z for r in rows for z in r.get("stages", ())]
            require(sum(z["matvecs"] for z in st) == s["matvecs"], name)
            spin_counts.update(
                practical_cases=1,
                completed=int(s["status"] == "complete"),
                force_stages=len(st),
                scored=sum("score" in r for r in rows),
            )
        archive = base / (name + ".npz")
        if archive.exists():
            with np.load(archive) as z:
                clocks = z["times"]
                clock(list(clocks), s["reached"], name)
                require(set(clocks) <= set(times), name)
                spin_counts["checked_roots"] += len(clocks)
                if not guard and clocks[-1] > 0 and q["config"]["n"] <= 8:
                    spin_counts["dense_terminal_replays"] += 1
    require(
        not ring_csv and not spin_csv and not spin_gates, "unmatched model CSV runs"
    )
    spin = json.loads((base / "verification.json").read_text())
    require(dict(spin_counts) == spin, ("spin verifier stale", dict(spin_counts), spin))
    return {"ring": ring, "spin": spin}


def representation():
    actual = table(OUT / "representation_vs_evolution.csv")
    expected = analysis.compression()

    def key(r):
        return r["model"], r["case"], float(r["t"]), int(r["n"]), int(r["bond"])

    left, right = {key(r): r for r in actual}, {key(r): r for r in expected}
    require(
        len(left) == len(actual) and len(right) == len(expected),
        "duplicate matched compression key",
    )
    covers(left, right, "matched compression journals")
    c = Counter()
    for k, r in right.items():
        fields(left[k], r, k)
        interval(r["signed_lower"], r["signed_upper"], k)
        require(
            0
            <= r["rank_floor"]
            <= min(r["achievable"], r["signed_upper"]) + SCORE_ATOL,
            k,
        )
        require(0 <= r["excess_lower"] <= r["excess_upper"] + SCORE_ATOL, k)
        c[r["model"]] += 1
    covers(c, MODELS, "all three compression models")
    ring = table(OUT / "ring_representation.csv")
    spin = table(OUT / "spin" / "representation.csv")
    for r in ring:
        require(
            Decimal(0) <= Decimal(r["lower_decimal"]) <= Decimal(r["upper_decimal"]),
            r["case"],
        )
        require(r["candidate_positive"] == "True" and int(r["cap"]) >= 1, r["case"])
    for r in spin:
        require(
            0
            <= float(r["physical_cut_lower"])
            <= float(r["feasible_upper"]) + SCORE_ATOL
            and int(r["constructed_bond"]) <= int(r["cap"]),
            "S120 sector compression",
        )
    return {
        "matched_rank_and_clock": dict(c),
        "ring_interval_rows": len(ring),
        "spin_sector_rows": len(spin),
    }


def diagnostics_tables():
    rows = json.loads((OUT / "stage_scaling.json").read_text())
    grid = {(r["model"], r["n"]) for r in rows}
    covers(
        grid, {(m, n) for m in MODELS for n in (8, 16, 32, 64)}, "fixed rank cost grid"
    )
    require(len(grid) == len(rows), "duplicate cost measurements")
    for r in rows:
        cfg = r["settings"]
        require(
            cfg["cap"] == r["cap"] == 4
            and cfg["work"] == r["work"] == 8
            and r["bond"] <= r["cap"]
            and 0 < r["coordinates"] <= 16 * r["n"] * r["cap"] ** 2
            and 0 <= r["iterations"] <= cfg["iterations"] == 4
            and r["matvecs"] >= r["iterations"],
            r["model"],
        )
        require(
            r["root_bytes"] > 0
            and r["process_peak_mib"] > 0
            and len(r["seconds"]) == 4
            and all(x > 0 for x in r["seconds"]),
            r["model"],
        )
        near(median(r["seconds"][1:]), r["median_warm_seconds"], r["model"])
    force = json.loads((OUT / "force_decomposition.json").read_text())
    grid = {(r["model"], r["cap"], r["budget"]) for r in force}
    covers(
        grid,
        {(m, c, k) for m in MODELS for c in (2, 4) for k in (4, 24)},
        "force diagnostic grid",
    )
    require(len(grid) == len(force), "duplicate force diagnostics")
    static = {}
    for r in force:
        k = (r["model"], r["cap"])
        require(
            0 < r["realized"] <= r["cap"]
            and 0 < r["dimension"]
            and r["condition"] >= 1,
            k,
        )
        require(
            all(
                isfinite(v) and v >= 0
                for v in r.values()
                if isinstance(v, (float, int))
            ),
            k,
        )
        near(
            hypot(r["relative_projected"], r["relative_outside_frame"]),
            r["relative_physical_galerkin"],
            (k, "Galerkin orthogonal split"),
        )
        require(
            r["relative_best_physical"] <= r["relative_physical_galerkin"] + ARITH_ATOL,
            k,
        )
        for field in (
            "dimension",
            "condition",
            "relative_projected",
            "relative_outside_frame",
            "relative_best_physical",
            "relative_physical_galerkin",
            "null_source_fraction",
        ):
            near(static.setdefault(k, r)[field], r[field], (k, field))
    return {
        "frozen_cost_cases": len(rows),
        "independent_force_problems": len(static),
        "force_diagnostic_rows": len(force),
    }


def main():
    receipts = {
        "pump": pump_journals(),
        "sector_guards": guarded_paths(),
        "model_specific": model_receipts(),
        "representation": representation(),
        "work_and_force": diagnostics_tables(),
        "independent_score_atol": SCORE_ATOL,
        "scalar_atol": ARITH_ATOL,
        "status": "passed",
    }
    output = OUT / "verification.json"
    output.write_text(json.dumps(receipts, indent=2, allow_nan=False) + "\n")
    print(json.dumps(receipts, indent=2))


if __name__ == "__main__":
    main()
