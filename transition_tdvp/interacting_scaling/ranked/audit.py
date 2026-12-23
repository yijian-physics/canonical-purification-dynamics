"""Regrade all first-attempt trajectories including the independent 17-site enclosure."""

from pathlib import Path
import csv, io, json, gzip, sys
import numpy as np
from .driver import HERE, PLAN, sha, model, ref, protocol, profile, asdict
from ..physical.direct import grid


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def certificate(run):
    raw = read(HERE / "signed.json.gz")
    rows = raw["logs"]
    table = np.loadtxt(HERE / "density48.txt")
    assert len(table) == 82 and len(rows) == len(run["events"]) == 3142
    assert len(run["logs"]) == 2887 and run["status"] == "inconclusive"
    assert all(x["steps"] == (16 if j < 17 else 1) for j, x in enumerate(run["logs"]))
    phase = json.loads((HERE / "phase.json").read_text())
    assert phase["offset"] < 1.0e-8 and phase["gauge"] < 1.0e-12 and phase["minimum"] > 0
    assert phase["count"] == 2870 and phase["phase"] < 1.0e-10
    time = run["observer"] + phase["secs"] + table[-1, -1] + raw["wall"]
    assert time < 420 and run["wall"] < run["limit"] <= 180
    assert max(raw["peak_rss"], phase["rss"]) < 2048
    cross = json.loads((HERE / "density_check.json").read_text())
    assert len(cross["records"]) == 82 and cross["rss"] < 2048 and cross["wall"] < 420
    for prior, record in zip(table, cross["records"]):
        _, t, d, e, probe, _ = prior
        assert record["t"] == t and record["rank"] <= 48 and record["old_gap"] < 1e-10
        assert (
            abs(record["increment"] - d) + abs(record["error"] - e) + abs(record["resid"] - probe)
            < 1e-9
        )
    sums = 0.0
    for j, (_, t, d, e, probe, _) in enumerate(table):
        sums += d
        assert abs(sums - e) < 1.0e-11 and d >= 0
        assert t == rows[272 + 35 * j]["time"]
        assert abs(rows[272 + 35 * j]["weighted"] - probe) < 1e-10
    vals = []
    for i, (x, z) in enumerate(zip(rows, run["events"])):
        assert (x["time"], x["idx"]) == (z["t"], z["idx"])
        if i < 272:
            assert x["u"] == z["u"] and x["idx"] == i // 16
            v = x["raw"]
        else:
            assert x["w"] == 4 and 0 <= x["gap"] < 1 and x["s"] > 0 and x["p"] > 0
            assert abs(x["error"] - table[(i - 272) // 35, 3]) < 1.0e-12
            v = (x["weighted"] * x["s"] + x["p"] * x["error"]) / (1 - x["gap"])
            assert abs(v - x["upper"]) < 1.0e-12
        vals.append(v + ref.GUARD)
    assert max(vals) < 0.01
    return vals, time


def grade(path):
    run = read(path)
    for file, check in run["hashes"].items():
        assert sha(HERE / file) == check
    a, n, study, status = map(run.get, ["arm", "n", "study", "status"])
    if a != "tight":
        assert asdict(profile(a)[1]) == run["policy"]
    assert 0 < run["rss"] < 2048 and 0 < run["wall"]
    assert run["limit"] <= 180 and run["observer"] <= 420
    events = run["events"]
    logs = run["logs"]
    assert events and logs
    time = run["observer"]
    vals = [e["upper"] for e in events]
    for e in events:
        if e["raw"] is not None:
            assert (
                e["raw"] >= 0
                and abs(e["upper"] - e["raw"] - e.get("radius", 0.0) - ref.GUARD) < 1.0e-12
            )
    assert status in ("complete", "budget", "loss", "inconclusive")
    if status == "loss":
        e = events[-1]
        assert e["raw"] - e.get("radius", 0) - ref.GUARD >= 0.01
    if study == "screen":
        ops = [(0.0, "xnoise", k) for k in range(n)]
        for t, h, _ in grid(run["clocks"], 0.025):
            ops.extend(
                [(t, "spin", -1)] + [(t, a, j) for a in ["xnoise", "znoise"] for j in range(n)]
            )
        for x in events:
            assert (x["t"], x["op"], x["site"]) == ops[x["idx"]]
        if status in ("complete", "inconclusive"):
            assert [e["idx"] for e in events if e["finish"]] == list(range(len(ops)))
            assert len(logs) == len(ops)
        if path.name == "tuned-s17v0.5.json.gz":
            vals, time = certificate(run)
            status = "complete"
        if a == "tight":
            assert len(run["convergence"]) == len(ops)
            assert max(run["convergence"]) < 0.002
    else:
        assert run["clocks"] == [0.0, *PLAN[study]]
        assert all(y["t"] > x["t"] for x, y in zip(events, events[1:]) if x["k"] == y["k"] == -1)
        if status == "complete":
            assert all(any(e["t"] == t and e["k"] == -1 for e in events) for t in run["clocks"])
            bath = [(e["t"], e["k"], e["det"]) for e in events if e["finish"]]
            assert bath == (
                [(t, k, t > model.TC) for t in model.TIMES for k in range(n // 2)]
                if study == "B"
                else []
            )
            for e in events:
                if e["finish"]:
                    u, det = protocol.exposure(e["t"], 20.0)
                    assert abs(e["u"] - u) < 1e-12 and det == e["det"]
    if status == "complete":
        assert all(v is not None and 0 <= v < 0.01 for v in vals)
        assert run["wall"] <= run["limit"]
    if not any(v is None for v in vals) and run["peak"] is not None:
        assert max(vals) == run["peak"]

    def highest(k):
        return max(i.get(k, 0) for i in logs)

    def count(k):
        return sum(i.get(k, 0) for i in logs)

    return dict(
        path=str(path.relative_to(HERE)),
        study=study,
        arm=a,
        n=n,
        V=run["V"],
        theta=run["theta"],
        status=status,
        limit=run["limit"],
        stopped=events[-1]["t"],
        last_k=events[-1].get("k", ""),
        steps=len(events),
        peak=max(vals) if all(v is not None for v in vals) else "",
        common=max((v for v, x in zip(vals, events) if x["common"] and v is not None), default=""),
        last=vals[-1],
        wall=run["wall"],
        cpu=run["cpu"],
        observer=time,
        rss=run["rss"],
        spin=sum(i["wall"] for i in logs if i.get("op") == "spin" or i.get("k") == -1),
        channels=sum(
            i["wall"] for i in logs if i.get("op") in ["xnoise", "znoise"] or i.get("k", -1) >= 0
        ),
        centers=sum(i["backend"] == "center" for i in logs),
        orbit=sum(i["backend"] == "orbit" for i in logs),
        calls=len(logs),
        retained=max(i["bond"] for i in events),
        work=highest("work_rank"),
        bytes=max(i["storage"] for i in events),
        scratch=highest("scratch_bytes"),
        max_dim=highest("max_dim"),
        iterations=count("iterations"),
        actions=count("matvecs"),
        rank_retries=count("rank_retries"),
        rejected=count("retries"),
        compression=highest("compression"),
        residual=highest("max_res"),
        action_s=count("action_s"),
        source_s=count("source_s"),
        solve_s=count("solve_s"),
        retract_s=count("retract_s"),
        guard=ref.GUARD,
        solver_status=logs[-1]["status"],
    )


def export(write=False):
    assert __debug__
    files = sorted(
        p
        for part in ["logs", "pilots", "repeats", "timing"]
        for p in (HERE / part).glob("*.json.gz")
    )
    jobs = {str(p.relative_to(HERE))[:-8]: read(p)["spec"] for p in files}
    values = [grade(p) for p in files]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(values[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(values)
    states = {x["path"]: x for x in values}
    ratio = []
    for i in range(3):
        x, y = [states[f"repeats/{i}-{name}.json.gz"] for name in ("base", "tuned")]
        assert x["status"] == y["status"] == "complete"
        ratio.append(x["wall"] / y["wall"])
    print(
        "runs",
        len(files),
        "passes",
        sum(a["status"] == "complete" for a in values),
        "ratios",
        ratio,
    )
    for file, data in [
        ("jobs.json", json.dumps(jobs, indent=2) + "\n"),
        ("scores.csv", buf.getvalue()),
    ]:
        if write:
            (HERE / file).write_text(data)
        else:
            assert (HERE / file).read_text() == data
    return values


if __name__ == "__main__":
    export("--write" in sys.argv)
