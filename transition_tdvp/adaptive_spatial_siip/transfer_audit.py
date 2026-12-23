"""Audit only the new spatial transfers. No archived trajectory source."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import median

from ..compact_siip.adaptive import Policy
from .sources import frozen_hash
from .transfer_runs import GUARD, HERE, OUT, predeclared


def finite(obj):
    if isinstance(obj, (float, int)):
        assert math.isfinite(obj)
    elif isinstance(obj, list):
        for part in obj:
            finite(part)
    elif isinstance(obj, dict):
        for part in obj.values():
            finite(part)


def audit_run(entry, run):
    info = run["info"]
    rows = run["rows"]
    times = entry["clocks"]
    assert len(rows) == info["steps"] + 1
    assert all(x["t"] < y["t"] for x, y in zip(rows, rows[1:]))
    assert rows[0]["t"] == times[0]
    actual = [x["t"] for x in rows if x["t"] in times]
    assert actual == [t for t in times if t <= rows[-1]["t"]]
    assert actual == [x["t"] for x in rows if x["checkpoint"]]
    assert rows[-1]["t"] <= times[-1]
    completed = actual == times
    assert info["complete"] == completed
    assert info["reached"] == rows[-1]["t"]
    assert info["final"] == rows[-1]["error"]
    assert info["total_s"] > 0.0
    first = None
    for row in rows:
        assert min(row["error"], row["skew"], row["norm_drift"], row["radius"]) >= 0.0
        assert row["upper"] == row["error"] + row["radius"] + GUARD + row.get("round_guard", 0.0)
        if first is None and row["upper"] >= 0.01:
            first = row["t"]
    peak = max(rows, key=lambda x: x["upper"])
    assert info["peak"] == peak["error"]
    assert info["peak_upper"] == peak["upper"]
    assert info["peak_t"] == peak["t"]
    assert info["common_peak"] == max(x["upper"] for x in rows if x["checkpoint"])
    assert first == info["first_fail"]
    assert info["passed"] == (completed and first is None)
    if info["solver"] == "spatial":
        assert info["conversion_error"] < 1.0e-12
        assert info["budget_s"] == entry["seconds"]
        assert info["generator_rank"] >= 2
        assert info["max_rank"] >= max(row["bond"] for row in rows)
        total = info["prepare_s"] + info["conversion_s"] + info["generator_s"] + info["driver_s"]
        assert abs(info["total_s"] - total) < 1.0e-8
        assert info["driver_s"] >= info["seconds"] - 1.0e-8
        assert info["fallback"] == 0
        # A budget interrupt inside a Krylov action leaves one constructor
        # with no completed force. That partial attempt is still in elapsed time.
        pending = info["tile_calls"] + info["sweep_calls"] - info["forces"] - info["probes"]
        assert pending == 0 or (pending == 1 and info["status"] == "budget")
        info = dict(info, interrupted_forces=pending)
        assert info["forces"] == info["solves"] == info["corrected"]
        assert not (info["tile_calls"] and info["sweep_calls"])
        if info["forces"] == 0:
            assert info["status"] in ("source workspace limit", "budget")
            assert not completed and not info["steps"]
        assert rows[0]["round_guard"] == max(0.0, rows[0]["submitted_error"] - rows[0]["error"])
        assert info["status"] and (not completed or info["status"] == "complete")
        assert info["backend"] == ("coupled" if info["steps"] else "input")
        if info["steps"]:
            assert info["forces"] >= info["steps"] and info["solves"] > 0
            assert all(b["step_forces"] > a.get("step_forces", 0) for a, b in zip(rows, rows[1:]))
            assert all(row["step_backend"] in info["backend"] for row in rows[1:])
            assert all(row["bond"] == row["step_max_rank"] for row in rows[1:])
            assert rows[-1]["step_solves"] <= info["solves"]
        if completed:
            assert info["steps"] > 0
    first_missing = next((t for t in times if t > info["reached"]), "")
    return dict(info, first_missing=first_missing)


def write(path, rows):
    with path.open("w", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def grouped_summary(key, series):
    a = series[0]
    endpoints = [r for rep in series for r in rep["records"]]
    costs = [r["total_s"] for r in series]

    def middle(name):
        return median(r[name] for r in series) if name in a else ""

    action = a["backend"]
    if a["solver"] == "spatial":
        action = "Tiled" if a["tile_calls"] else "RealAction" if a["sweep_calls"] else "none"

    return dict(
        **key,
        solver=a["solver"],
        backend=a["backend"],
        action=action,
        status=a["status"],
        repeats=len(series),
        passed=all(r["passed"] for r in series),
        reach=min(r["reached"] for r in series),
        first_fail=a["first_fail"],
        first_missing=a.get("first_missing", ""),
        peak_time=a["peak_t"],
        peak=max(r["peak"] for r in series),
        peak_upper=max(r["peak_upper"] for r in series),
        final=a["final"],
        common_upper=a["common_peak"],
        worst_skew=max(r["skew"] for r in endpoints),
        worst_norm_drift=max(r["norm_drift"] for r in endpoints),
        worst_negative=max((r["negative"] for r in endpoints if r["negative"] != ""), default=""),
        sec=median(costs),
        lo=min(costs),
        hi=max(costs),
        rss_mib=max(r["rss_mib"] for r in series),
        observer_rss_mib=max(r.get("observer_rss_mib", r["rss_mib"]) for r in series),
        generator_rank=a.get("generator_rank", ""),
        initial_rank=a.get("initial_rank", ""),
        max_rank=a.get("max_rank", a.get("bond", "")),
        accepted_peak_rank=max((r["bond"] for r in endpoints if "bond" in r), default=""),
        work_rank=a.get("work_rank", ""),
        steps=a["steps"],
        forces=a["forces"],
        interrupted_forces=a.get("interrupted_forces", ""),
        probes=a.get("probes", ""),
        solves=a.get("solves", ""),
        tile_calls=a.get("tile_calls", ""),
        sweep_calls=a.get("sweep_calls", ""),
        iterations=a.get("iterations", ""),
        corrections=a.get("corrected", ""),
        retries=a.get("retries", a.get("rejects", "")),
        rank_retries=a.get("rank_retries", ""),
        residual=a.get("max_res", a.get("maxres", "")),
        post_residual=a.get("post_res", ""),
        missing=a.get("missing", ""),
        retained=a.get("retained", ""),
        fallback=a.get("fallback", ""),
        preparation_s=middle("prepare_s"),
        conversion_s=middle("conversion_s"),
        conversion_error=a.get("conversion_error", ""),
        supplied_error=endpoints[0].get("submitted_error", ""),
        retracted_error=endpoints[0]["error"],
        initial_upper=endpoints[0]["upper"],
        ref_radius=max(r["radius"] for r in endpoints),
        initial_cut=a.get("initial_cut", ""),
        generator_s=middle("generator_s"),
        probe_s=middle("probe_s"),
        setup_s=middle("setup_s"),
        source_s=middle("source_s"),
        solve_s=middle("solve_s"),
        retract_s=middle("retract_s"),
        compression=a.get("compression", ""),
        max_dim=a.get("max_dim", ""),
        misses=a.get("misses", ""),
        observer_s=middle("observer_s"),
    )


def audit(out, sections=("direct", "scale")):
    plan = json.loads((out / "cases.json").read_text())
    assert plan == predeclared()
    assert (len(plan["direct"]), len(plan["scale"])) == (6, 22)
    comparison = []
    counts = {}
    for group in sections:
        files = {p.name for p in out.glob(f"{group}_*.json.gz")}
        assert files == {f"{group}_{i:02d}.json.gz" for i in range(len(plan[group]))}
        count = 0
        for spec in plan[group]:
            idx = spec["id"]
            data = json.loads(gzip.decompress((out / f"{group}_{idx:02d}.json.gz").read_bytes()))
            finite(data)
            assert data["policy"] == asdict(Policy())
            assert data["idx"] == idx and data["group"] == group
            assert data["case"] == {
                k: v for k, v in spec.items() if k not in ("id", "seconds", "clocks")
            }
            assert set(data["hashes"]) == {
                "compact_siip/adaptive.py",
                "adaptive_spatial_siip/transfer.py",
                "adaptive_spatial_siip/transfer_runs.py",
                "adaptive_spatial_siip/transfer_scale.py",
            }
            for f, digest in data["hashes"].items():
                path = HERE.parent / f
                assert digest in (
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    frozen_hash(path),
                ), f
            records = data["runs"]
            assert len(records) == (9 if group == "direct" else 1)
            keys = dict(group=group, id=idx, **data["case"])
            grouped = {}
            for record in records:
                info = audit_run(spec, record)
                info["records"] = record["rows"]
                if info["solver"] == "spatial":
                    count += len(record["rows"])
                grouped.setdefault(info["solver"], []).append(info)
            if group == "direct":
                assert set(grouped) == {"spatial", "legacy", "full-core"}
                assert all(len(v) == 3 for v in grouped.values())
                initial = [
                    r["rows"][0].get("submitted_error", r["rows"][0]["error"]) for r in records
                ]
                assert max(initial) - min(initial) < 1.0e-12
                assert [r["rep"] for r in records] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
            else:
                assert list(grouped) == ["spatial"]
            for series in grouped.values():
                comparison.append(grouped_summary(keys, series))
        counts[group] = count
        print(
            group,
            count,
            "signed candidate endpoints",
            sum(
                r["passed"] for r in comparison if r["group"] == group and r["solver"] == "spatial"
            ),
            "passing cases",
        )
    if len(sections) == 2:
        write(out / "comparison.csv", comparison)
    return comparison


def audit_resources(out, primary):
    """Independent verification against the already audited primary traces."""
    from .transfer_resource import POLICY, SECONDS

    directory = out / "cap20"
    selected = {r["id"] for r in primary if r["group"] == "scale" and r["status"] != "complete"}
    manifest = predeclared()["scale"]
    assert {p.name for p in directory.glob("*.json.gz")} == {
        f"probe_{i:02d}.json.gz" for i in selected
    }
    results = []
    total = 0
    for i in sorted(selected):
        parent = json.loads(gzip.decompress((out / f"scale_{i:02d}.json.gz").read_bytes()))
        data = json.loads(gzip.decompress((directory / f"probe_{i:02d}.json.gz").read_bytes()))
        finite(data)
        assert data["idx"] == i and data["group"] == "cap20" and data["case"] == parent["case"]
        resource = "adaptive_spatial_siip/transfer_resource.py"
        expected = dict(parent["hashes"])
        expected[resource] = hashlib.sha256((HERE.parent / resource).read_bytes()).hexdigest()
        assert data["hashes"] == expected
        assert data["policy"] == asdict(POLICY) == {**parent["policy"], "cap": 20}
        assert SECONDS == 60.0
        (run,) = data["runs"]
        info = audit_run(dict(manifest[i], seconds=SECONDS), run)
        assert info["forces"] > 0 and info["sweep_calls"] > 0
        assert all(r["bond"] <= 20 for r in run["rows"])
        opening = run["rows"][0]
        provided = parent["runs"][0]["rows"][0]["submitted_error"]
        assert abs(provided - opening["submitted_error"]) < 1.0e-12
        assert abs(provided - opening["error"]) <= info["initial_cut"] + 2e-7
        total += len(run["rows"])
        info["records"] = run["rows"]
        results.append(grouped_summary(dict(group="cap20", id=i, **data["case"]), [info]))
    write(directory / "comparison.csv", results)
    print(
        "cap20",
        total,
        "signed candidate endpoints",
        sum(r["passed"] for r in results),
        "passing cases",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--section", choices=("direct", "scale"))
    p.add_argument("--resources", action="store_true")
    a = p.parse_args()
    if a.resources and a.section == "direct":
        p.error("resource controls require scaling results")
    primary = audit(a.out, [a.section] if a.section else ["direct", "scale"])
    if a.resources:
        from .transfer_long import audit as audit_extensions

        audit_resources(a.out, primary)
        audit_extensions(a.out)
