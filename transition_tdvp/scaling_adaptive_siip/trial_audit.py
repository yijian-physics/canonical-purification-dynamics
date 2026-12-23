"""Validate paired endpoints, reductions and ratios without loading archived results."""

import gzip
import json
from statistics import median
from pathlib import Path
from ..adaptive_spatial_siip.crossing import save
from ..adaptive_spatial_siip.crossing_audit import TIMES, read, audit_case
from ..adaptive_spatial_siip.transfer_runs import predeclared
from ..compact_siip import adaptive, scaling
from . import trials
from .trials import OUT, ROOT, digest
from .transfer_audit import verify_trace
from .cross_audit import signed


def get(job):
    case, method, rep, opts = job
    folder = trials.path(case, method, rep)
    meta = json.loads((folder / "meta.json").read_text())
    alg = adaptive if method.startswith("base") else scaling
    assert meta["job"] == list(job) and meta["base"] == trials.BASE
    assert meta["driver"] == digest(Path(trials.__file__))
    assert meta["transfer"] == digest(trials.HERE / "transfer.py")
    assert meta["solver"] == alg.__name__ and meta["rss"] < 2048
    assert meta["policy"] == vars(alg.Policy(**opts))
    assert alg.__name__.replace(".", "/") + ".py" in meta["files"]
    for name, h in meta["files"].items():
        source = (ROOT / name).resolve()
        assert source.is_relative_to(ROOT) and digest(source) == h
    if case in ("pair", "seeded"):
        record = json.loads(gzip.decompress((folder / "run.json.gz").read_bytes()))
        s = record["info"]
        spec = predeclared()["scale"][int(case == "pair")]
        verify_trace(spec, record["rows"], s, record["submitted"])
        assert s["solver_module"] == alg.__name__
        passed = s["passed"]
        key = s["input_hash"]
        upper = s["peak_upper"]
        matvecs = s["action_count"]
        active = s.get("active_dim", s["max_dim"])
        total = s["total_s"]
        peak_t = s["peak_t"]
        calls = [s]
    else:
        steps = read(folder, "steps.csv.gz")
        signed(steps)
        calls = read(folder, "calls.csv.gz")
        if case == "seven":
            s, _ = audit_case(folder, 7, 0.5, "trial", strict=False)
        else:
            (s,) = read(folder, "summary.csv")
            assert len(calls) == 1 and len(steps) == 1 + calls[0]["steps"]
            assert all(x["phase"] == "A" and x["delta"] == 2.0e-6 for x in steps)
            times = [x["t"] for x in steps]
            assert times[0] == 0 and all(a < b for a, b in zip(times, times[1:]))
            if s["status"] == "complete":
                assert set(TIMES) <= set(times) and times[-1] == 1.2
        assert all(
            "coupled" in c["backend"] or c["backend"] in ("site", "midpoint", "orbit")
            for c in calls
        )
        assert s["upper"] == max(x["error"] + x["delta"] for x in steps)
        passed = s["status"] == "complete" and s["upper"] < 0.01
        assert s["passed"] == str(passed)
        key = "product"
        upper = s["upper"]
        peak_t = s["peak_t"]
        active = max(c.get("active_dim", 0) for c in calls) or s["max_dim"]
        matvecs = ""
        if alg is scaling:
            traces = read(folder, "forces.csv.gz")
            assert len(traces) == s["corrected"]
            assert sum(r["iterations"] for r in traces) == s["iterations"]
            assert all(r["method"] == "tile" and 0 < r["active"] <= r["full"] for r in traces)
            matvecs = sum(r["matvecs"] for r in traces)
        total = s["total_s"]
    assert 0 < total and s["rss_mib"] < 2048
    return dict(
        case=case,
        method=method,
        trial=rep,
        cap=meta["policy"]["cap"],
        status=s["status"],
        passed=passed,
        upper=upper,
        peak_t=peak_t,
        total_s=total,
        rss_mib=s["rss_mib"],
        observer_s=s["observer_s"],
        solve_s=s["solve_s"],
        source_s=s["source_s"],
        retract_s=s["retract_s"],
        setup_s=s["setup_s"],
        rank=s["max_rank"],
        work=s["work_rank"],
        full=s["max_dim"],
        active=active,
        iterations=s["iterations"],
        misses=s["misses"],
        actions=matvecs,
        retries=s["retries"],
        **{
            k: sum(r.get(k, 0) or 0 for r in calls)
            for k in ("warm", "restarts", "fallbacks", "select_s", "transport_s", "adaptive_misses")
        },
        input=key,
    )


def audit(partial=False):
    rows = [
        get(job)
        for job in trials.jobs()
        if not partial or (trials.path(*job[:3]) / "meta.json").exists()
    ]
    if partial:
        return rows
    assert len(rows) == 28
    for case in ("pair", "seven", "seeded", "five"):
        assert len({r["input"] for r in rows if r["case"] == case}) == 1
    summary = []
    for case in trials.PAIRS:
        for field in ("total_s", "rss_mib", "solve_s", "upper"):
            parts = []
            for name in ("base", "candidate"):
                points = [r for r in rows if r["case"] == case and r["method"] == name]
                assert [r["trial"] for r in points] == [0, 1, 2]
                assert all(r["passed"] and r["cap"] == 80 for r in points)
                parts.append([r[field] for r in points])
            a, b = parts
            ratios = [x / y for x, y in zip(a, b)]
            summary.append(
                dict(
                    case=case,
                    metric=field,
                    base=median(a),
                    base_low=min(a),
                    base_high=max(a),
                    candidate=median(b),
                    low=min(b),
                    high=max(b),
                    paired_ratio=median(ratios),
                    r0=ratios[0],
                    r1=ratios[1],
                    r2=ratios[2],
                )
            )
    save(OUT / "summary.csv", rows)
    save(OUT / "pairs.csv", summary)
    print(len(rows), "isolated runs and", len(summary), "paired comparisons")
    return rows


if __name__ == "__main__":
    audit()
