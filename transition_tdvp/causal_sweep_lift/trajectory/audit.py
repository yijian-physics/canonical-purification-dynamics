"""Read-only Test A audit. Regrade every prefix, including stopped branches."""

import argparse
from collections import Counter
import csv
import gzip
import io
import json
from math import sqrt
from pathlib import Path
from . import checks, feasibility
from .schedules import old, setup, identity, DATA
from ...predictor_drift_lift.trajectory import audit as prev
from ...adaptive_support_bond_lift.trajectory import audit as legacy
from ...context_corrected_lift.trajectory.audit import near, assess

BASE = ("ranked", "joint", "joint_refined")
COMPARE = {"sweep": "joint", "sweep_refined": "joint_refined"}
ARMS = (*BASE, *COMPARE)
LIMIT, GUARD = 0.01, old.GUARD


def read(data, i, arm):
    if arm in ("ranked", "joint"):
        return prev.read(data, i, arm, "own")
    with gzip.open(data / f"{i}-{arm}-own.json.gz") as f:
        job = json.load(f)
    n, v = old.CASES[i]
    assert (job["n"], job["V"], job["producer"], job["method"], job["arm"]) == (
        n,
        v,
        arm,
        "own",
        arm,
    )
    assert 0 < job["rss"] < 2048 and job["wall"] >= job["seconds"] > 0
    if arm in COMPARE:
        from .campaign import identity as live

        ident = live()
    else:
        ident = identity()
    for k, z in ident.items():
        assert job[k] == z, k
    assert 0 <= job["mesh_s"] <= job["A"][0]["elapsed"]
    assert job["ceiling"] == setup(n, v, arm.endswith("_refined"))[0]
    assert [(r["t"], r["p"]) for r in job["branches"]] == [
        (t, p) for t in old.clocks(v) for p in old.baths(t, v)
    ]
    return job


def long_validate(job):
    n, v, arm = job["n"], job["V"], job["arm"]
    rows = job["A"]
    if arm == "ranked":
        legacy.spin(rows, n, v, arm)
        return
    assert rows[0]["t"] == 0.0 and rows[0]["error"] < 1.0e-10
    assert all(a["elapsed"] <= b["elapsed"] for a, b in zip(rows, rows[1:]))
    seq = iter(rows[1:])
    idx = 0
    for t, h, anchor in old.lift.grid(old.clocks(v), job.get("ceiling", 0.05)):
        for k, op in enumerate(old.lift.strang(n, v, h)):
            idx += 1
            r = next(seq)
            assert (r["t"], r["h"], r["idx"], r["op"], r["j"], r["d"], r["arg"]) == (
                t,
                h,
                k,
                op.kind,
                op.j,
                op.width,
                op.arg,
            )
            if arm in COMPARE:
                checks.gate(r, n)
            else:
                legacy.verify(r, n, "joint")
            assert r["history"] == idx
            if r["elapsed"] > old.DEADLINES["A"]:
                assert r["status"] == "budget" and next(seq, None) is None
                return
        z = next(seq)
        assert (z["t"], z["h"], z["idx"], z["op"]) == (t, h, -1, "A")
        assert abs(z["error"] - r["error"]) <= z["split"] + 1.0e-8
        assert z["split"] <= z["error"] + r["error"] + 1.0e-8
    assert next(seq, None) is None and rows[-1]["status"] == "complete"


def bound(channels, n):
    """If d* > 2 tolerance + actual compression, adjacent signed checks cannot both pass."""
    radius = LIMIT - GUARD
    width = n - 1
    assert width in (4, 6)
    distances = []
    for r in channels:
        w = r["w"]
        j, d = r["j"], r["d"]
        l = old.core.geometry(n, j, d, width, width)[0]
        assert l <= r["left"] and r["left"] + w <= l + width
        optimum = r["best" + str(width)]
        assert optimum <= r["best"] + 1.0e-7
        assert optimum <= r["before"] + r["cut_distance"] + r["error"] + 1.0e-7
        if optimum > 2 * radius + r["cut_distance"] + 1.0e-7:
            assert max(r["before"], r["error"]) >= radius
        distances.append((optimum, optimum - r["cut_distance"] - 2 * radius))
    return dict(
        largest_optimum=max(x[0] for x in distances),
        no_pair=max(x[1] for x in distances) > 1.0e-7,
        excess=max(x[1] for x in distances),
    )


def branch(job, item):
    arm, n, v = job["arm"], job["n"], job["V"]
    lift = arm != "ranked"
    budget_arm = "joint" if lift else "ranked"
    t = item["t"]
    spin = [r for r in job["A"] if r["t"] <= t]
    bath = item.get("B", [])
    probe = item.get("probe", {})
    final = probe.get("P", [])
    stages = [("A", spin), ("B", bath), ("P", final)]
    all_rows = [r for _, rows in stages for r in rows]
    if item["status"] != "complete":
        assert item["status"] in ("A stop", "B stop", "budget")
        if not bath:
            assert job["A"][-1]["status"] == "budget"
            stage = "A"
        elif not final:
            assert item["bt"] > 30 and bath[-1]["layer_status"] == "budget"
            stage = "B"
        else:
            assert probe["status"] != "complete"
            stage = "P"
        partial = assess([(k, s) for k, s in stages if s])
        return dict(
            status="budget", first=partial["first"] or stage, stop=stage, peak=partial["peak"]
        )
    assert spin[-1]["op"] == "A" and spin[-1]["t"] == t
    near(spin[-1]["elapsed"], item["at"])
    assert (
        probe["status"] == "complete"
        and item["at"] <= 180
        and item["bt"] <= 30
        and probe["time"] <= 12
    )
    if arm in COMPARE:
        checks.branch(item, n)
    else:
        legacy.bath(item, n, budget_arm)
        legacy.probe(probe, item, n, budget_arm, lift)
    matched = [r for r in spin if r["op"] == "A" and r["t"] in old.clocks(v)]
    matched.extend(r for r in bath if r["op"] == "endpoint" or "loss4" in r)
    matched.append(final[-1])
    assert [r["t"] for r in matched if r["op"] == "A"] == [a for a in old.clocks(v) if a <= t]
    summary = assess(stages)
    summary.update(
        common_peak=max(r["error"] for r in matched) + GUARD,
        A=item["at"],
        B=item["bt"],
        P=probe["time"],
        digest=item["digest"],
        standalone=item["at"] + item["bt"] + probe["time"],
        incremental=final[-1]["incremental"],
        loss4=final[-1]["loss4"],
        stored=max(r["bond"] for r in all_rows),
        work=max(r.get("work_rank", 0) for r in all_rows),
    )
    for stage, rows in stages:
        summary[stage + "_peak"] = max(r["error"] for r in rows) + GUARD
        summary[stage + "_final"] = rows[-1]["error"]
    assert summary["common_peak"] <= summary["peak"] + 1.0e-9
    if lift:
        gates = [r for r in all_rows if "defect" in r]
        if arm in COMPARE:
            checks.history(gates, n)
        else:
            prev.feedback_path(gates, "joint", n)
        mix = [r for r in gates if r["op"] == "mix"]
        summary.update(
            gates=len(gates),
            corrections=sum(r["meta"].get("feedback", {}).get("accepted", False) for r in gates),
            split_peak=max(r.get("split", 0.0) for r in spin),
            split_path_peak=max(r["error"] for r in spin if r["op"] != "A") + GUARD,
            **bound([r for r in bath + final if "loss4" in r], n),
        )
        if summary["no_pair"]:
            assert summary["status"] != "pass"
        for tag, key in (("fixed", "loss4"), ("selected", "loss")):
            vals = [max(0.0, r[key]) for r in mix]
            summary[tag + "_max"] = max(vals)
            summary[tag + "_sum"] = sum(vals)
            summary[tag + "_sqrt_sum"] = sum(map(sqrt, vals))
    return summary


def any_interval(job, item, score, cert):
    """Match exact post-spin events to all eligible maximal proper intervals."""
    key = (job["n"], job["V"], item["t"], item["p"])
    ext = cert[key]
    sequence = item["B"] + item["probe"]["P"]
    rows = [r for r in sequence if "loss4" in r]
    assert len(rows) == len(ext)
    prev_error = score["A_final"]
    for r in sequence:
        if "defect" in r:
            near(r["before"], prev_error, 1e-7)
        prev_error = r["error"]
    excess = []
    for r, (j, d, center, free) in zip(rows, ext):
        assert (r["j"], r["d"]) == (j, d)
        near(r["best" + str(job["n"] - 1)], center, 1e-7)
        excess.append(free - 2 * (LIMIT - GUARD) - r["cut_distance"])
    score.update(
        any_optimum=max(q[3] for q in ext), any_excess=max(excess), any_no_pair=max(excess) > 1e-7
    )
    assert score["any_optimum"] <= score["largest_optimum"] + 1e-7
    if score["any_no_pair"]:
        assert score["status"] != "pass" and score["no_pair"]


def summarize(job, cert=None):
    long_validate(job)
    arm, n, v = job["arm"], job["n"], job["V"]
    rows = job["A"]
    measured = [*rows]
    t_b = t_p = 0.0
    scores = []
    for item in job["branches"]:
        score = branch(job, item)
        if cert is not None and arm != "ranked" and item["status"] == "complete":
            any_interval(job, item, score, cert)
        scores.append(dict(arm=arm, n=n, V=v, t=item["t"], p=item["p"], **score))
        measured.extend(item.get("B", []))
        measured.extend(item.get("probe", {}).get("P", []))
        t_b += item.get("bt", 0.0)
        t_p += item.get("probe", {}).get("time", 0.0)
    t_a = rows[-1]["elapsed"]
    near(t_a + t_b + t_p, job["seconds"], 1.0e-7)
    obs = sum(r.get("observer_s", 0.0) for r in measured)
    assert 0 < obs <= job["wall"] - job["seconds"] + 1.0e-5
    gates = [r for r in measured if "defect" in r]
    channels = [r for r in gates if r["op"] == "mix"]
    all_mix = Counter(r["backend"] for r in measured if r["op"] == "mix" and "backend" in r)
    fields = dict(
        arm=arm,
        n=n,
        V=v,
        ceiling=job.get("ceiling", 0.05 if arm == "joint" else ""),
        branches=len(scores),
        passed=sum(r["status"] == "pass" for r in scores),
        A=t_a,
        B=t_b,
        P=t_p,
        solver=job["seconds"],
        observer=obs,
        wall=job["wall"],
        rss=job["rss"],
        probes=sum("probe" in r for r in job["branches"]),
        spin_steps=sum(r["op"] == "A" for r in rows) - 1,
        spin_status=rows[-1]["status"],
        spin_peak=max(r["error"] for r in rows) + GUARD,
        spin_final=rows[-1]["error"],
        spin_end_time=rows[-1]["t"],
        continuous_peak=max(r["error"] for r in rows if r["op"] == "A") + GUARD,
        split_path_peak=max((r["error"] for r in rows if r["op"] != "A"), default=0) + GUARD
        if gates
        else "",
        split_peak=max((r.get("split", 0.0) for r in rows), default=0.0) if gates else "",
        split_final=rows[-1].get("split", ""),
        spin_mixes=sum(r["op"] == "mix" for r in rows),
        channels=json.dumps(all_mix, sort_keys=True),
        stored=max(r["bond"] for r in measured),
        work=max(r.get("work_rank", 0) for r in measured),
    )
    if gates:
        fbs = [r["meta"]["feedback"] for r in gates if "feedback" in r["meta"]]
        fields.update(
            **checks.decomposition(rows),
            gates=len(gates),
            corrections=sum(fb["accepted"] for fb in fbs),
            steering_attempts=sum("attempt" in r["meta"] for r in gates),
            composed=sum(r["meta"].get("composed", False) for r in gates),
            prior_age=max(fb["age"] for fb in fbs),
            moment_age=max(
                (age for r in gates for side, cut, age in r["meta"].get("moments", [])), default=0
            ),
            moment_uses=sum(bool(r["meta"].get("moments")) for r in gates),
            moment_storage=max(r["meta"].get("moment_bytes", 0) for r in gates),
            attempts=sum(len(r["meta"]["trials"]) for r in channels),
            retries=sum(len(r["meta"]["trials"]) - 1 for r in channels),
            scratch=max(r["bill"]["estimated_peak"] for r in gates),
            split=max(r["split_rank"] for r in gates),
            inherited=max(r["exterior_rank"] for r in gates),
            defect=max(r["defect"] for r in gates),
            max_cut=max(r["displacement"] for r in gates),
            feedback_s=sum(fb["seconds"] for fb in fbs),
            memory=max(fb["bytes"] for fb in fbs),
            query=max(r.get("r", r["meta"].get("attempt", [r["left"], r["w"]])[1]) for r in gates),
            reach=max(fb["hi"] - fb["lo"] for fb in fbs),
        )
    return scores, fields


def inventory(scores, totals, arms):
    """Compare preparations once each. Branch counts share their spin prefixes."""

    def key(r):
        return (r["n"], r["V"], r["t"], r["p"])

    def ok(r):
        return r["status"] == "pass"

    expected = {(n, v, t, p) for n, v in old.CASES for t in old.clocks(v) for p in old.baths(t, v)}
    assert len(expected) == 184
    maps = {}
    table = {}
    for arm in arms:
        own = [r for r in scores if r["arm"] == arm]
        assert len(own) == 184
        maps[arm] = index = {key(r): r for r in own}
        assert set(index) == expected
        jobs = [r for r in totals if r["arm"] == arm]
        assert len(jobs) == len(old.CASES)
        assert sum(r["branches"] for r in jobs) == len(own)
        statuses = Counter(r["status"] for r in own)
        long = [r for r in jobs if r["V"] in (0.5, 4.0)]
        assert len(long) == 4
        passing_spin = lambda r: r["spin_status"] == "complete" and r["spin_peak"] < LIMIT
        assert sum(ok(r) for r in own) == sum(r["passed"] for r in jobs)
        rec = table[arm] = dict(
            passed=statuses["pass"],
            statuses=statuses,
            stops=statuses["budget"],
            common=sum(r.get("common_peak", float("inf")) < LIMIT for r in own),
            spin_passed=sum(passing_spin(r) for r in jobs),
            long_spin_passed=sum(passing_spin(r) for r in long),
            worst_long_peak=max(r["spin_peak"] for r in long),
            worst_long_endpoint=max(r["spin_final"] for r in long if r["spin_status"] == "complete")
            if any(r["spin_status"] == "complete" for r in long)
            else None,
            first=Counter(r["first"] for r in own if r["first"]),
            solver_s=sum(r["solver"] for r in jobs),
            observer_s=sum(r["observer"] for r in jobs),
            wall_s=sum(r["wall"] for r in jobs),
            rss=max(r["rss"] for r in jobs),
            max_bond=max(r["stored"] for r in jobs),
            max_work=max(r["work"] for r in jobs),
            low_probe=[
                sum(ok(r) for r in own if r.get("loss4", 1) <= 1.0e-4),
                sum(r.get("loss4", 1) <= 1.0e-4 for r in own),
            ],
        )
        if arm != "ranked":
            rec.update(
                single_gate_limit=sum(r.get("largest_optimum", 0) >= LIMIT - GUARD for r in own),
                adjacent_limit=sum(r.get("no_pair", False) for r in own),
                any_single_gate_limit=sum(r.get("any_optimum", 0) >= LIMIT - GUARD for r in own),
                any_adjacent_limit=sum(r.get("any_no_pair", False) for r in own),
                low_path=[
                    sum(ok(r) for r in own if r.get("fixed_max", 1) <= 1.0e-4),
                    sum(r.get("fixed_max", 1) <= 1.0e-4 for r in own),
                ],
                low_selected=[
                    sum(ok(r) for r in own if r.get("selected_max", 1) <= 1.0e-4),
                    sum(r.get("selected_max", 1) <= 1.0e-4 for r in own),
                ],
            )
    changes = {}
    for new, before in COMPARE.items():
        if new not in maps:
            continue
        saved, lost = [], []
        for k, first in maps[before].items():
            last = maps[new][k]
            if ok(first) and not ok(last):
                lost.append(k)
            if not ok(first) and ok(last):
                saved.append(k)
            for f in (
                "fixed_max",
                "fixed_sum",
                "fixed_sqrt_sum",
                "split_peak",
                "loss4",
                "largest_optimum",
            ):
                if f in first and f in last:
                    near(first[f], last[f], 2e-7)
        assert len(saved) - len(lost) == table[new]["passed"] - table[before]["passed"]
        changes[new] = dict(
            before=before,
            gains=len(saved),
            regressions=len(lost),
            lost=lost,
            cost_ratio=table[new]["solver_s"] / table[before]["solver_s"],
        )
    with gzip.open(old.ROOT / "scores.csv.gz", "rt") as f:
        prior = {
            (r["arm"], int(r["n"]), float(r["V"]), float(r["t"]), float(r["p"])): r
            for r in csv.DictReader(f)
            if r["method"] == "own" and r["arm"] in ("ranked", "joint")
        }
    assert len(prior) == 2 * len(expected)
    replicates = {}
    for arm in ("ranked", "joint"):
        paired = [(r, prior[(arm, *k)]) for k, r in maps[arm].items()]
        replicates[arm] = dict(
            changed_grade=sum(r["status"] != p["status"] for r, p in paired),
            changed_export=sum(r.get("digest") != p["digest"] for r, p in paired),
            max_delta_peak=max(abs(r["peak"] - float(p["peak"])) for r, p in paired),
        )
    return dict(count=len(expected), arms=table, paired=changes, reproduction=replicates)


def csv_text(rows):
    output = io.StringIO()
    writer = csv.DictWriter(
        output, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def audit(data=DATA, write=False, base=False):
    assert __debug__
    cert = feasibility.load()
    rows, totals = [], []
    arms = BASE if base else ARMS
    for arm in arms:
        for i in range(len(old.CASES)):
            scores, fields = summarize(read(data, i, arm), cert)
            rows.extend(scores)
            totals.append(fields)
    result = inventory(rows, totals, arms)
    if not base:
        dumps = {
            "scores.csv.gz": csv_text(rows),
            "totals.csv": csv_text(totals),
            "decision.json": json.dumps(result, allow_nan=False, sort_keys=True, indent=2) + "\n",
        }
        for name, payload in dumps.items():
            f = data.parent / name
            if write:
                content = payload.encode()
                f.write_bytes(gzip.compress(content, mtime=0) if name.endswith(".gz") else content)
            else:
                observed = (
                    gzip.decompress(f.read_bytes()).decode()
                    if name.endswith(".gz")
                    else f.read_text()
                )
                assert observed == payload, name
    print("Connected A", {arm: r["passed"] for arm, r in result["arms"].items()})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--base", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    print(json.dumps(audit(args.data, args.write, args.base), indent=2))
