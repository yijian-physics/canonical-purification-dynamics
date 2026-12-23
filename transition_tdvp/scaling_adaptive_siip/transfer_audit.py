"""Check fresh spatial transfers, reconstruct outcomes and produce side-by-side data."""

import argparse
import gzip
import hashlib
import json
import subprocess
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from ..adaptive_spatial_siip import transfer_runs as run
from ..adaptive_spatial_siip.transfer_audit import finite, write
from ..compact_siip import adaptive
from . import transfer as driver

OUT = driver.HERE / "transfer_data"
ROOT = driver.HERE.parents[1]
REVIEWED_PASSES = {1, 3, 5, 6, 7, 8, 9, 10, 12}


@lru_cache(None)
def base_digest(name):
    data = subprocess.check_output(["git", "show", f"{driver.BASE}:{name}"], cwd=ROOT)
    return hashlib.sha256(data).hexdigest()


def verify_trace(spec, rows, info, supplied):
    times = spec["clocks"]
    assert rows and len(rows) == info["steps"] + 1
    assert rows[0]["t"] == times[0] == supplied["t"]
    assert rows[0]["submitted_error"] == supplied["error"]
    assert rows[0]["radius"] == supplied.get("radius", 0.0)
    assert all(a["t"] < b["t"] for a, b in zip(rows, rows[1:]))
    assert rows[-1]["t"] == info["reached"] <= times[-1]
    checkpoints = [r for r in rows if r["t"] in times]
    assert [r["t"] for r in checkpoints] == [t for t in times if t <= info["reached"]]
    assert all(r["checkpoint"] == (r["t"] in times) for r in rows)
    assert info["complete"] == (len(times) == len(checkpoints))
    assert info["complete"] == (info["status"] == "complete")
    assert info["conversion_error"] < 1.0e-12
    for j, r in enumerate(rows):
        assert min(r["error"], r["norm_drift"], r["radius"], r["skew"]) >= 0.0
        assert r["negative"] == "" or r["negative"] >= 0.0
        assert len(r["ranks"]) == spec["n"] - 1
        assert r["bond"] == max(r["ranks"]) <= info["max_rank"]
        assert len(bytes.fromhex(r["fingerprint"])) == 32
        bound = max(r["error"], 0.0 if j else supplied["error"]) + r["radius"] + 2.0e-6
        assert abs(bound - r["upper"]) < 1.0e-14
        if j:
            assert rows[j - 1].get("step_forces", 0) < r["step_forces"] <= info["forces"]
            assert r["step_max_rank"] == r["bond"]
            assert r["step_backend"] in info["backend"]
            assert rows[j - 1].get("step_elapsed_s", 0) < r["step_elapsed_s"] <= info["seconds"]
    peak = max(rows, key=lambda r: r["upper"])
    first = next((r["t"] for r in rows if r["upper"] >= 0.01), None)
    assert first == info["first_fail"]
    assert peak["upper"] == info["peak_upper"]
    assert peak["t"] == info["peak_t"] and peak["error"] == info["peak"]
    assert max(r["upper"] for r in checkpoints) == info["common_peak"]
    assert info["final"] == rows[-1]["error"]
    assert info["passed"] == (info["complete"] and first is None)
    assert info["history_bytes"] == sum(r["history_bytes"] for r in rows)
    assert info["limit_mib"] == driver.LIMIT_MIB
    assert info["rss_mib"] <= info["limit_mib"] or not info["complete"]
    assert info["rss_mib"] <= info["observer_rss_mib"]
    assert info["budget_s"] == spec["seconds"]
    assert 0.0 < info["seconds"] <= info["driver_s"] + 1.0e-10
    assert info["observer_s"] > 0.0
    assert (
        abs(
            sum(info[k] for k in ("prepare_s", "conversion_s", "generator_s", "driver_s"))
            - info["total_s"]
        )
        < 1.0e-9
    )
    actions = info["tile_calls"] + info["sweep_calls"] + info["local_calls"]
    if info["steps"]:
        assert info["solves"] >= info["steps"] and info["forces"] >= info["steps"]
    if info["forces"]:
        assert actions and info["action_count"] > 0 and info["action_s"] > 0.0
    else:
        assert not info["complete"]
    return dict(
        accepted_peak_rank=max(r["bond"] for r in rows),
        raw_peak=max(r["error"] for r in rows),
        raw_peak_t=max(rows, key=lambda x: x["error"])["t"],
        last_checkpoint=checkpoints[-1]["t"],
        final_upper=rows[-1]["upper"],
        worst_skew=max(r["skew"] for r in rows),
        worst_norm_drift=max(r["norm_drift"] for r in rows),
        worst_negative=max((r["negative"] for r in rows if r["negative"] != ""), default=""),
        supplied_error=supplied["error"],
        retracted_error=rows[0]["error"],
        initial_upper=rows[0]["upper"],
        reference_radius=max(r["radius"] for r in rows),
        first_missing=next((t for t in times if t > info["reached"]), ""),
        endpoints=len(rows),
    )


def check_record(data, method, group, spec):
    finite(data)
    assert data["driver"] == driver.digest(Path(driver.__file__))
    assert data["base"] == driver.BASE
    assert data["method"] == method and data["group"] == group
    assert data["spec"] == spec
    if method == "base":
        module = adaptive
    else:
        from ..compact_siip import scaling as module
    assert data["policy"] == asdict(module.Policy())
    info = data["info"]
    assert info["solver"] == "spatial" and info["solver_module"] == module.__name__
    assert module.__name__.replace(".", "/") + ".py" in data["hashes"]
    for file in ("transfer.py", "transfer_runs.py", "transfer_scale.py"):
        assert "transition_tdvp/adaptive_spatial_siip/" + file in data["hashes"]
    for path, sha in data["hashes"].items():
        assert Path(path).suffix == ".py" and (ROOT / path).resolve().is_relative_to(ROOT)
        assert sha == (base_digest(path) if method == "base" else driver.digest(ROOT / path)), path
    metric = verify_trace(spec, data["rows"], info, data["submitted"])
    if method == "candidate":
        for line in (driver.HERE / "frozen.sha256").read_text().splitlines():
            digest, name = line.split()
            assert data["hashes"][name] == digest
        details = info["details"]
        assert info["forces"] == len(details) == info["solves"]
        assert info["iterations"] == sum(d["iterations"] for d in details)
        assert info["matvecs"] >= sum(d["matvecs"] for d in details)
        assert info["action_count"] == info["matvecs"] + info["probes"]
        assert info.get("stream_peak", 0) <= data["policy"]["workspace"]
        assert all(
            0 < d["active"] <= d["full"] and len(d["ranks"]) == spec["n"] + 1 for d in details
        )
        assert all(d["method"] in ("tile", "sweep", "local") for d in details)
        for key in ("tile", "sweep", "local"):
            assert info[key + "_calls"] >= sum(d["method"] == key for d in details)
        assert info["misses"] == sum(d["rel"] > data["policy"]["rtol"] for d in details)
    else:
        assert info["action_count"] >= info["iterations"]
        assert not info["local_calls"]
        assert not (info["tile_calls"] and info["sweep_calls"])
    metric["kernel"] = (
        "+".join(k for k in ("tile", "sweep", "local") if info[k + "_calls"]) or "input"
    )
    if method == "base":
        metric["active_dim"] = info["max_dim"]
        metric["matvecs"] = info["action_count"] - info["probes"]
    result = {key: s for key, s in spec.items() if key not in ("clocks", "seconds")}
    status = "pass" if info["passed"] else "accuracy miss" if info["complete"] else "incomplete"
    reviewed = group == "direct" or spec["id"] in REVIEWED_PASSES
    return dict(
        group=group,
        **result,
        method=method,
        reviewed_pass=reviewed,
        outcome=status,
        **metric,
        **{k: v for k, v in run.trim(info).items() if k != "fallback"},
        fallback=info.get("fallbacks", info["fallback"]),
    )


def verify_inputs(group, idx, row):
    """Reconstruct the physical input hash and its signed initial score."""
    case = (run.direct_grid() if group == "direct" else run.grid())[idx]
    if group == "direct":
        y, t, g, _ = run.initial(case.family, case.prep)
        (score,) = run.scores(case.family, case.prep, [(t[0], y)])
    else:
        y, t, g, _ = run.scale_input(case)
        (score,) = run.scale_scores(case, [(t[0], y)])
    assert driver.inputs(y, g) == row["input_hash"]
    assert abs(score["error"] - row["supplied_error"]) < 1.0e-9


def audit(out=OUT, base_only=False, rescore=False, primary_only=False):
    plan = run.predeclared()
    assert plan == json.loads((run.OUT / "cases.json").read_text())
    cases = {(group, s["id"]): s for group, items in plan.items() for s in items}
    names = {key: f"{key[0]}_{key[1]:02d}.json.gz" for key in cases}
    methods = ("base",) if base_only else ("base", "candidate")
    for method in methods:
        assert {p.name for p in (out / method).glob("*.json.gz")} == set(names.values())
    results = []
    shared = {}
    for (group, i), spec in cases.items():
        records = []
        for method in methods:
            data = json.loads(gzip.decompress((out / method / names[group, i]).read_bytes()))
            row = check_record(data, method, group, spec)
            if method == "base" and rescore:
                verify_inputs(group, i, row)
            if records:
                assert row["input_hash"] == records[0]["input_hash"]
                assert abs(row["supplied_error"] - records[0]["supplied_error"]) < 1.0e-12
            prefix = shared.setdefault((method, row["input_hash"]), data["rows"])
            for a, b in zip(prefix, data["rows"]):
                assert (a["t"], a["fingerprint"]) == (b["t"], b["fingerprint"])
                assert abs(a["error"] - b["error"]) < 1e-10
            records.append(row)
        results.extend(records)
    assert (
        len({r["input_hash"] for r in results if r["group"] == "scale" and r["id"] in (15, 16)})
        == 1
    )
    for method in methods:
        for group in plan:
            rr = [r for r in results if r["method"] == method and r["group"] == group]
            print(
                method,
                group,
                sum(r["passed"] for r in rr),
                "/",
                len(rr),
                "passes,",
                sum(r["endpoints"] for r in rr),
                "signed endpoints,",
                "reviewed passes lost",
                [r["id"] for r in rr if r["reviewed_pass"] and not r["passed"]],
            )
    if not base_only and not primary_only:
        repeats = []
        trials = {
            (r["group"], r["id"])
            for r in results
            if r["status"] == "budget" and (r["reviewed_pass"] or r["method"] == "base")
        }
        for method in methods:
            assert {p.name for p in (out / "twice" / method).glob("*.json.gz")} == {
                names[k] for k in trials
            }
            for group, i in sorted(trials):
                before = next(
                    r for r in results if (r["group"], r["id"], r["method"]) == (group, i, method)
                )
                spec = cases[group, i]
                data = json.loads(
                    gzip.decompress((out / "twice" / method / names[group, i]).read_bytes())
                )
                assert data["repeat_driver"] == driver.digest(driver.HERE / "transfer_repeat.py")
                row = check_record(data, method, group, dict(spec, seconds=2 * spec["seconds"]))
                assert row["input_hash"] == before["input_hash"]
                for a, b in zip(shared[method, row["input_hash"]], data["rows"]):
                    assert (a["t"], a["fingerprint"]) == (b["t"], b["fingerprint"])
                print(
                    "double budget",
                    method,
                    group,
                    i,
                    row["outcome"],
                    row["reached"],
                    row["peak_upper"],
                )
                repeats.append(row)
        if repeats:
            write(out / "twice" / "comparison.csv", repeats)
        recovered = {(r["method"], r["group"], r["id"]) for r in repeats if r["passed"]}
        for row in results:
            if row["reviewed_pass"] and not row["passed"]:
                key = (row["method"], row["group"], row["id"])
                assert row["status"] == "budget" and key in recovered, key
    if not base_only:
        write(out / "comparison.csv", results)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--primary-only", action="store_true")
    p.add_argument("--rescore-inputs", action="store_true")
    args = p.parse_args()
    audit(args.out, args.base_only, args.rescore_inputs, args.primary_only)
