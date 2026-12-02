"""Audit the deposited artifacts without integrating trajectories or rescoring roots."""

# ruff: noqa: RUF007 -- The verification CLI also runs on macOS Python 3.9.

import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "results"
SLACK = 2e-9


def check(condition, context):
    if not condition:
        raise ValueError(context)


def near(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=2e-12)


def table(name):
    with (DATA / name).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(rows, f"empty table {name}")
    return rows


def index(rows, *keys):
    out = {tuple(row[key] for key in keys): row for row in rows}
    check(len(out) == len(rows), f"duplicate {keys} in {rows[0]}")
    return out


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def interval(row, lo="signed_lower", hi="signed_upper", point="signed_actual"):
    a, b = float(row[lo]), float(row[hi])
    check(
        math.isfinite(a) and math.isfinite(b) and -SLACK <= a <= b + SLACK,
        f"invalid signed interval at {row}",
    )
    if row.get(point) not in (None, ""):
        check(
            a - SLACK <= float(row[point]) <= b + SLACK,
            f"point outside interval: {row}",
        )
    return a, b


def clock(rows, opening, key="steps"):
    check(rows[0]["t"] == 0 and near(rows[1]["t"], opening), "vacuum/opening times")
    check(rows[0][key] == rows[1][key] == 0, "force step counted in the rank opening")
    for i in range(1, len(rows)):
        check(rows[i]["t"] > rows[i - 1]["t"], "checkpoint time is not increasing")
        if i >= 2:
            check(
                rows[i][key] > rows[i - 1][key],
                "missing smooth step between checkpoints",
            )


def controls():
    summary = index(table("control_summary.csv"), "file")
    folder = DATA / "control"
    check(
        {(p.name,) for p in folder.glob("*.json")} == summary.keys(),
        "refresh control summary",
    )
    flags = Counter()
    total = 0
    steps = 0
    for (name,), row in summary.items():
        run = json.loads((folder / name).read_text())
        records = run["records"]
        clock(records, run["opening"])
        check(
            near(records[-1]["t"], run["reached"])
            and near(row["reached"], run["reached"]),
            name,
        )
        check(run["steps"] == records[-1]["steps"] == int(row["steps"]), name)
        complete = near(run["requested"], run["reached"])
        check(
            (run["status"] == "complete") == complete
            and run["status"] == row["status"],
            name,
        )
        check(near(row["observed_peak"], max(rec["signed"] for rec in records)), name)
        for rec in records:
            check(
                0 <= rec["negative"] <= rec["signed"] + SLACK
                and abs(rec["norm"] - 1) < 1e-8,
                name,
            )
        flags[run["status"]] += 1
        steps += run["steps"]
        total += len(records)
    return {
        "cases": len(summary),
        "status": dict(flags),
        "smooth_steps": steps,
        "scored_checkpoints": total,
    }


def pump():
    folder = DATA / "pump"
    summaries = index(table("pump/summary.csv"), "file")
    samples = table("pump/checkpoints.csv")
    by_time = {(r["file"], float(r["t"])): r for r in samples}
    check(len(samples) == len(by_time), "duplicate pump clock")
    check(
        summaries.keys() == {(f.name,) for f in folder.glob("n*.json")},
        "refresh pump_summary",
    )
    counts = Counter()
    steps = points = 0
    for (name,), row in summaries.items():
        run = json.loads((folder / name).read_text())
        c = run["case"]
        events = run["events"]
        clock(events, c["opening"])
        check(
            [e["kind"] for e in events[:2]] == ["vacuum", "opening"]
            and all(e["kind"] == "tdvp" for e in events[2:]),
            name,
        )
        complete = near(c["stop"], run["reached"])
        check(
            complete == (not run["failure"])
            and (row["failure"] or "") == run["failure"],
            name,
        )
        check(
            near(events[-1]["t"], run["reached"])
            and near(run["reached"], row["reached"]),
            name,
        )
        check(near(row["peak_upper"], max(e["signed_upper"] for e in events)), name)
        for e in events:
            q = by_time[name, e["t"]]
            a, b = interval(e)
            interval(q)
            check(
                near(q["signed_lower"], a)
                and near(q["signed_upper"], b)
                and int(q["steps"]) == e["steps"],
                name,
            )
            check(float(q["single_cut_floor"]) <= b + SLACK, name)
        counts["complete" if complete else run["failure"]] += 1
        steps += events[-1]["steps"]
        points += len(events)
    check(points == len(samples), "pump checkpoint coverage")
    audits = table("pump/archive_audit.csv")
    archives = defaultdict(list)
    for row in audits:
        archives[row["file"]].append(row)
    check(
        archives.keys() == {p.name for p in folder.glob("n*.npz")},
        "refresh pump_audit for the final archives",
    )
    for name, records in archives.items():
        path = folder / name
        sha = digest(path)
        with np.load(path, allow_pickle=False) as z:
            check(list(z["times"]) == [float(r["t"]) for r in records], name)
            check(list(z["indices"]) == [int(r["index"]) for r in records], name)
            for r in records:
                n = int(r["n"])
                j = int(r["index"])
                check(f"x{j}_0" in z.files and f"x{j}_{n - 1}" in z.files, name)
                check(r["sha256"] == sha and abs(float(r["norm"]) - 1) < 1e-8, name)
                if r["negative_part"]:
                    check(
                        float(r["negative_part"]) <= float(r["signed_upper"]) + SLACK,
                        name,
                    )
    return {
        "cases": len(summaries),
        "status": dict(counts),
        "smooth_steps": steps,
        "scored_checkpoints": points,
        "hashed_root_archives": len(archives),
        "archived_roots": len(audits),
    }, by_time


def spin():
    folder = DATA / "spin/connected"
    audit = json.loads((DATA / "spin/verification.json").read_text())
    summaries = index(audit["cases"], "file")
    check(
        summaries.keys() == {(p.name,) for p in folder.glob("*.json.gz")},
        "refresh spin_audit",
    )
    scored = table("spin/connected_scaling.csv")
    by_time = {(r["file"], float(r["t"])): r for r in scored}
    check(len(scored) == len(by_time), "duplicate connected S120 clock")
    raw = {}
    counts = Counter()
    steps = stages = points = 0
    for (name,), row in summaries.items():
        path = folder / name
        with gzip.open(path, "rt") as f:
            run = json.load(f)
        raw[name] = run
        spec = run["spec"]
        log = run["rows"]
        scores = run["scores"]
        clock(scores, spec[6])
        check(
            [(r["kind"], r["t"]) for r in log[:2]]
            == [("vacuum", 0.0), ("opening", spec[6])],
            name,
        )
        check(near(scores[0]["signed_upper"], 0), name)
        time = spec[6]
        i = 0
        stages_here = 0
        order = spec[8] if len(spec) > 8 else 2
        for r in log[2:]:
            if r["kind"] == "censored":
                check(r is log[-1] and near(r["t"], time), name)
                continue
            check(
                r["kind"] == "tdvp" and r["h"] > 0 and near(r["t"] - time, r["h"]), name
            )
            stages_here += sum(k in r for k in ("first", "midpoint", "third", "fourth"))
            time = r["t"]
            i += 1
        check(
            stages_here == i * order
            and i == row["steps"]
            and row["force_stages"] == stages_here,
            name,
        )
        complete = near(time, spec[3])
        check(complete == (row["status"] == "completed"), name)
        counts[row["status"]] += 1
        for s in scores:
            q = by_time[name, s["t"]]
            a, b = interval(s)
            interval(q)
            check(
                s["t"] <= time + 1e-11
                and near(a, q["signed_lower"])
                and near(b, q["signed_upper"]),
                name,
            )
        archive = path.with_suffix("").with_suffix(".npz")
        check(
            digest(path) == row["journal_sha256"]
            and digest(archive) == row["tensors_sha256"],
            name,
        )
        with np.load(archive, allow_pickle=False) as z:
            check(list(z["times"]) == [s["t"] for s in scores], name)
        steps += i
        stages += stages_here
        points += len(scores)
    signs = table("spin/connected_sign.csv")
    for s in signs:
        q = by_time[s["file"], float(s["t"])]
        check(
            float(s["negative_part_fro"]) <= float(q["signed_upper"]) + SLACK, s["file"]
        )
    check(
        len(signs) == audit["sign_checks"]
        and stages == audit["force_stages"]
        and steps == audit["tc_steps"],
        "spin receipt totals",
    )
    check(len(by_time) == points, "spin checkpoint coverage")
    return (
        {
            "cases": len(raw),
            "status": dict(counts),
            "smooth_steps": steps,
            "force_stages": stages,
            "scored_checkpoints": points,
            "negative_part_checks": len(signs),
            "hashed_journal_archive_pairs": len(raw),
        },
        by_time,
        raw,
    )


def supplemental(pump_samples, spin_samples):
    observer_counts = {}
    pump_max_excess = 0.0
    for path in sorted(DATA.glob("observer*.csv")):
        rows = table(path.name)
        observer_counts[path.name] = len(rows)
        for row in rows:
            if "signed_lower" in row:
                a, b = interval(row, point="signed_reference_distance")
                if "archive" in row or "observer_connected_tn" in path.name:
                    name = row.get("archive", row.get("block", ""))
                    source = Path(name).stem if name.endswith(".npz") else name
                    raw = spin_samples[source + ".json.gz", float(row["t"])]
                    lo, hi = interval(raw)
                    check(max(lo, a) <= min(hi, b) + SLACK, path.name)
            elif "signed_actual" in row:
                raw = pump_samples[
                    Path(row["archive"]).with_suffix(".json").name, float(row["t"])
                ]
                a, b = interval(raw)
                v = float(row["signed_actual"])
                pump_max_excess = max(pump_max_excess, a - v, v - b)
                check(pump_max_excess <= SLACK, path.name)
    expected = (
        "observer_pump_dense12.csv",
        "observer_size12.csv",
        "observer_size14.csv",
        "observer_connected_intervals.csv",
    )
    check(
        all(k in observer_counts for k in expected),
        "missing independent observer tables",
    )
    matched = table("matched_connected.csv")
    for r in matched:
        arr = pump_samples if r["model"] == "pump" else spin_samples
        q = arr[r["source"], float(r["t"])]
        a, b = interval(r, "lower", "upper", "direct")
        l, h = interval(q)
        check(max(a, l) <= min(b, h) + SLACK, r["source"])
    floor = defaultdict(list)
    for r in table("rank_floors.csv"):
        floor[r["model"], r["n"], r["t"]].append(
            (int(r["cap"]), float(r["signed_lower"]))
        )
    for k, v in floor.items():
        s = [a for _, a in sorted(v)]
        check(all(a >= -SLACK and b <= a + SLACK for a, b in zip(s, s[1:])), k)
    return {
        "observer_rows": observer_counts,
        "dense_pump_positive_excess": pump_max_excess,
        "matched_rows": len(matched),
        "physical_rank_floor_rows": sum(map(len, floor.values())),
    }


def opening_conservation(raw):
    scans = defaultdict(list)
    for r in table("opening_audit.csv"):
        n = int(r["n"])
        rank = n - int(r["model"] == "pump")
        rate = 2 * rank
        check(int(r["kernel_source_rank"]) == rank and near(r["gain_rate"], rate), r)
        check(
            near(r["leading_coefficient"], math.sqrt(rate))
            and 0 < float(r["minimum_relative_smooth_residual"]) <= 1,
            r,
        )
        check(
            float(r["reversed_branch_signed"]) > 0
            and float(r["reversed_square_difference"]) < 1e-11,
            r,
        )
        scans[r["model"], n].append(
            (float(r["h"]), abs(1 - float(r["distance_over_sqrt_h"]) / math.sqrt(rate)))
        )
    for group in scans.values():
        errors = [p[1] for p in sorted(group)]
        check(
            errors[0] < 1e-3
            and all(b >= a - 1e-10 for a, b in zip(errors, errors[1:])),
            "opening sqrt(h) refinement",
        )
    rows = table("conserved_diagonal.csv")
    terminal = {}
    for r in rows:
        run = raw[r["source"]]
        time = float(r["t"])
        ops = [s for s in run["rows"] if s["kind"] == "tdvp" and s["t"] <= time]
        receipts = [s["balance"] for s in ops if "balance" in s]
        check(len(ops) == int(r["steps"]), r["source"])
        check(
            int(r["accepted_diagonal_corrections"])
            == sum(k["accepted"] for k in receipts),
            r["source"],
        )
        check(
            near(r["cumulative_correction"], sum(k["displacement"] for k in receipts)),
            r["source"],
        )
        interval(r, "lower", "upper")
        if near(time, run["spec"][3]):
            terminal[r["n"], r["balanced"]] = (float(r["lower"]), float(r["upper"]))
    for n in {key[0] for key in terminal}:
        check(
            terminal[n, "True"][1] < terminal[n, "False"][0],
            f"terminal conservation comparison N={n}",
        )
    return {
        "opening_cases": len(scans),
        "opening_refinements": sum(map(len, scans.values())),
        "matched_conservation_checkpoints": len(rows),
        "matched_terminal_sizes": sorted({int(k[0]) for k in terminal}),
    }


def block_spin():
    sources = {}
    folder = DATA / "spin"
    paths = sorted(folder.glob("b*.json"))
    for path in paths:
        source = json.loads(path.read_text())
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as tensors:
            times = tensors["times"]
            check("roots" in tensors.files, path.name)
        rows = source["steps"]
        check(len(times) == len(rows) and near(times[-1], source["stop"]), path.name)
        clock([dict(r, t=float(t)) for r, t in zip(rows, times)], source["opening"])
        for t, r in zip(times, rows):
            check(r["stages"] == 4 * r["steps"], path.name)
            sources[source["width"], source["mesh"], source["opening"], float(t)] = r
    rows = table("spin/block_scaling.csv")
    index(rows, "n", "block", "mesh", "opening", "t")
    for r in rows:
        interval(r)
        n, width = int(r["n"]), int(r["block"])
        widths = [min(width, n - i) for i in range(0, n, width)]
        key = tuple(float(r[k]) for k in ("mesh", "opening", "t"))
        check(len(widths) == int(r["block_count"]), r)
        check(max(sources[(w, *key)]["steps"] for w in widths) == int(r["steps"]), r)
        check(int(r["force_stages"]) == 4 * int(r["steps"]), r)
    return {
        "scored_checkpoints": len(rows),
        "block_sizes": sorted({int(r["block"]) for r in rows}),
        "local_journal_archive_pairs": len(paths),
        "local_checkpoint_count": len(sources),
    }


def sign_checks(pump_samples, spin_samples):
    branches = table("branch_audit.csv")
    index(branches, "model", "file", "t")
    for b in branches:
        pump_case = b["model"] == "pump"
        ext = ".json" if pump_case else ".json.gz"
        sample = (pump_samples if pump_case else spin_samples)[
            Path(b["file"]).stem + ext, float(b["t"])
        ]
        lo, hi = interval(b)
        check(
            near(lo, sample["signed_lower"]) and near(hi, sample["signed_upper"]),
            b["file"],
        )
        check(abs(1 - float(b["stored_norm"])) < 1e-8, b["file"])
        for field, factor in (
            ("outside_empty_dark", 1),
            ("negative_part", 1),
            ("hermitian_defect", 2),
        ):
            if b[field]:
                # Large dark-support norms come from square roots of subtracted contractions.
                tol = 1e-7 if field == "outside_empty_dark" else SLACK
                check(0 <= float(b[field]) <= factor * hi + tol, b["file"])
    replay = defaultdict(list)
    for r in table("pump/every_step.csv"):
        replay[r["run"] + ".json"].append((float(r["t"]), float(r["signed_actual"])))
    coincident = 0
    for case, values in replay.items():
        events = {t: r for (f, t), r in pump_samples.items() if f == case}
        check(len(values) == int(events[max(events)]["steps"]) + 2, case)
        check(all(s < t for (s, _), (t, _) in zip(values, values[1:])), case)
        for t, v in values:
            check(math.isfinite(v) and v >= 0, case)
            if t in events:
                check(near(v, events[t]["signed_actual"]), case)
                coincident += 1
        check(near(values[-1][0], max(events)), case)
    terminal = table("pump_terminal.csv")
    for r in terminal:
        n, t = int(r["n"]), float(r["t"])
        q = pump_samples[Path(r["archive"]).with_suffix(".json").name, t]
        a, b = interval(r, point="dense_signed")
        lo, hi = interval(q)
        check(t == n * n and max(a, lo) <= min(b, hi) + SLACK, r["archive"])
        neg = float(r["negative_part_lower"])
        check(
            near(
                neg,
                math.sqrt(
                    sum(
                        float(r[k]) ** 2
                        for k in (
                            "negative_filled",
                            "negative_one_hole",
                            "negative_two_holes",
                        )
                    )
                ),
            )
            and neg <= b + SLACK,
            r["archive"],
        )
        if r["dense_negative"]:
            check(
                neg <= float(r["dense_negative"]) + SLACK
                and float(r["dense_negative"]) <= float(r["dense_signed"]) + SLACK,
                r["archive"],
            )
    return {
        "branch_rows": dict(Counter(r["model"] for r in branches)),
        "pump_every_step_runs": len(replay),
        "pump_every_step_points": sum(map(len, replay.values())),
        "pump_every_step_matching_checkpoints": coincident,
        "pump_sector_terminal_sizes": sorted(int(r["n"]) for r in terminal),
    }


def main():
    control = controls()
    pump_report, pump_samples = pump()
    spin_report, spin_samples, spin_runs = spin()
    supplement = supplemental(pump_samples, spin_samples)
    result = {
        "control": control,
        "pump": pump_report,
        "connected_spin": spin_report,
        "independent": supplement,
        "opening_and_conservation": opening_conservation(spin_runs),
        "block_spin": block_spin(),
        "branch_and_terminal_sign": sign_checks(pump_samples, spin_samples),
    }
    result["passed"] = True
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    temporary = DATA / "verification.json.tmp"
    temporary.write_text(serialized)
    temporary.replace(DATA / "verification.json")
    print(serialized, end="")


if __name__ == "__main__":
    main()
