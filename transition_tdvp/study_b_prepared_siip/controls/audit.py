"""Read-only verification of the prepared-control journals. Optionally rebuild CSV."""

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

from . import bank as b
from . import run

PAIRS = b.HERE / "paired"


def load(p):
    return json.loads(p.read_text())


def verify_bank():
    sha, path = (b.HERE / "matrix.sha256").read_text().strip().split()
    assert sha == hashlib.sha256(Path(path).read_bytes()).hexdigest()
    sha, path = (b.HERE / "extensions.sha256").read_text().strip().split()
    assert sha == hashlib.sha256(Path(path).read_bytes()).hexdigest()
    items = {}
    distributions = {}
    for key, mode, h, seed, d in b.names():
        meta = load(b.META / (key + ".json"))
        assert (key, mode, seed, d) == (meta["key"], meta["mode"], meta["seed"], meta["depth"])
        assert meta["probability"] == b.PROB and meta["exposure"] == b.EXPOSURE
        assert meta["drift"] < 1e-10 and meta["input_radius"] < 1e-8 and 0 < meta["rss"] < 2048
        assert len(meta["digest"]) == 64 and max(meta["bonds"]) == meta["rank"]
        assert all(meta[k] > 0 for k in ("prep_wall", "save_wall", "observe_wall"))
        assert all(g["left"] == max(0, meta["j"] - (g["w"] - 2) // 2) for g in meta["geom"])
        if mode == "bridge":
            assert meta["half"] == h == meta["n"] // 2 and meta["guard"] == 2 * b.GUARD
            assert meta["orthogonality"] < 1e-10
            assert all(abs(g["loss"] - b.bridge.ENT) < 1e-10 for g in meta["geom"])
        else:
            assert meta["half"] is None and meta["guard"] == b.GUARD
            assert max(meta["spectra"], meta["window4"], meta.get("isometry", 0)) < 1e-10
            losses = distributions.setdefault(mode, [])
            losses.append(meta["geom"][0]["loss"])
        items[key] = meta
    assert len(items) == 35 and all(np.ptp(z) < 1e-9 for z in distributions.values())
    for seed in b.CONFIG["exterior"]["seeds"]:
        hi, lo, orig = [items[f"{k}-{seed}-8"] for k in ("high", "low", "uncoupled")]
        assert hi["rank"] == lo["rank"] == orig["rank"] == 64
        assert hi["geom"][0]["loss"] >= 0.1 and lo["geom"][0]["loss"] < 1e-4
        assert abs(orig["geom"][0]["loss"]) < 1e-9
    assert items["uncoupled-120215-0"]["rank"] == 4
    return items


def validate(row, item):
    assert row["key"] == item["key"]
    if row["status"] == "memory":
        assert not row["passed"]
        return
    assert row["digest"] == item["digest"]
    assert 0 < row["assembly"] <= row["seconds"] and row["cpu"] > 0 and row["load"] > 0
    assert 0 < row["load_rss"] <= row["rss"] <= row["total_rss"] < 2048
    assert row["observer"] > 0 and row["calls"]
    if row["arm"].startswith("new"):
        assert row["solver_sha"] == hashlib.sha256(run.SOLVER.read_bytes()).hexdigest()
    if row["disabled"]:
        assert "orbit" not in row["backend"]
        if not row["arm"].startswith("new"):
            assert row["orbit_blocks"] and all(c["backend"] != "orbit" for c in row["calls"])
    if item["half"] and row["arm"] == "stock":
        assert row["backend"] == "orbit"
    trace = row["trace"]
    assert trace[0]["u"] == 0.0 and trace[0]["upper"] < 0.01
    assert all(0 <= a["u"] < d["u"] <= b.EXPOSURE for a, d in zip(trace, trace[1:]))
    for step in trace:
        assert abs(step["p"] + 0.5 * np.expm1(-2 * step["u"])) < 1e-14
        assert step["radius"] >= 0
        assert abs(step["upper"] - step["error"] - step["radius"] - item["guard"]) < 1e-12
    peak = max(z["upper"] for z in trace)
    assert peak == row["peak"]
    assert row["first_fail"] == next((z["u"] for z in trace if z["upper"] >= 0.01), None)
    assert trace[-1]["rank"] == row["out"]
    passed = (
        row["status"] == "complete"
        and row["seconds"] < run.BUDGET
        and row["observer"] < run.OBSERVER
        and peak < 0.01
        and trace[-1]["u"] == b.EXPOSURE
    )
    assert row["passed"] == passed
    if row["redo"]:
        assert len(row["calls"]) >= 2
    if passed and item["n"] <= 11:
        assert row["density"] >= 0 and row["relative"] >= 0


def summarize(row, item, p):
    validate(row, item)
    data = {k: item[k] for k in ("key", "n", "half", "mode", "depth", "seed", "rank")}
    data.update({f"L{g['w']}": g["loss"] for g in item["geom"]})
    data.update(
        {name: int(p[name]["rank"]) for name in ("initial", "target", "update", "final_velocity")}
    )
    data.update(
        {
            k: row.get(k)
            for k in (
                "arm",
                "passed",
                "status",
                "backend",
                "peak",
                "seconds",
                "cpu",
                "rss",
                "out",
                "storage",
                "first_fail",
                "assembly",
                "load",
                "observer",
                "observer_cpu",
                "total_rss",
                "relative",
                "redo",
                "orbit_blocks",
            )
        }
    )
    calls = row.get("calls", [])
    for field in (
        "forces",
        "solves",
        "iterations",
        "matvecs",
        "retries",
        "rank_retries",
        "setup_s",
        "source_s",
        "solve_s",
        "action_s",
        "retract_s",
    ):
        data[field] = sum(c.get(field, 0) for c in calls)
    for field in (
        "work_rank",
        "scratch_bytes",
        "real_cache",
        "compression",
        "max_res",
        "force_cut",
    ):
        data[field] = max([c.get(field, 0) for c in calls] + [0])
    data["velocity_bond"] = max(
        [v.get("work", 0) for c in calls for v in c.get("details", [])] + [0]
    )
    return data


def audit(write=False):
    assert __debug__
    inputs = verify_bank()
    profiles = load(b.HERE / "profiles.json")
    assert inputs.keys() == profiles.keys()
    assert all(0 < p["rss"] < 2048 and p["wall"] < run.OBSERVER for p in profiles.values())
    expected = {run.LOGS / (key + "_" + arm + ".json") for key, arm in run.jobs()}
    assert set(run.LOGS.glob("*.json")) == expected
    rows = []
    for path in sorted(expected):
        row = load(path)
        k = row["key"]
        assert path.stem == k + "_" + row["arm"]
        rows.append(summarize(row, inputs[k], profiles[k]))
    from . import halves, repeat

    for h, arm, _ in halves.check():
        meta = load(halves.DIR / f"join{h}_prep.json")
        item = dict(meta, mode="bridge", depth=0, seed=0)
        profiles = {
            x: {"rank": meta["ranks"][y]}
            for x, y in zip(
                ("initial", "target", "update", "final_velocity"),
                ("input", "target", "update", "velocity"),
            )
        }
        rec = summarize(load(halves.DIR / f"join{h}_{arm}.json"), item, profiles)
        for z in meta["geom"]:
            rec["unc" + str(z["w"])] = z["uncertainty"]
        rows.append(rec)
        inputs[item["key"]] = item
    ratios = {str(h): repeat.check(h) for h in (7, 9)}
    journal = b.HERE / "ratios.json"
    if write:
        journal.write_text(json.dumps(ratios, indent=2, allow_nan=False) + "\n")
    else:
        assert load(journal) == ratios
    print("Cold pairs", ratios)
    labels = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO()
    output = csv.DictWriter(stream, fieldnames=labels, lineterminator="\n")
    output.writeheader()
    output.writerows(rows)
    filename = b.HERE / "summary.csv"
    if write:
        filename.write_text(stream.getvalue())
    else:
        assert filename.read_text() == stream.getvalue()
    print(
        "Controls",
        len(inputs),
        "inputs",
        len(rows),
        "attempts",
        sum(r["passed"] for r in rows),
        "passed",
    )
    return rows


if __name__ == "__main__":
    audit("--write" in sys.argv)
