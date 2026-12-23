"""Rebuild connected grades independently. No new solver calls or implicit retries."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from collections import Counter
from math import sqrt
from . import campaign as c
from ...adaptive_support_bond_lift.trajectory import audit as legacy
from ...context_corrected_lift.trajectory.audit import near, grade, check_feedback
from ...adaptive_spatial_siip.crossing import save

GUARD, LIMIT = c.GUARD, 0.01
ACTIVE = (*c.PRIMARY, *c.FACTORIAL)


def read(data, i, producer, method):
    arm = producer if method in ("own", c.COLD) else method
    with gzip.open(data / f"{i}-{producer}-{method}.json.gz", "rt") as f:
        job = json.load(f)
    n, v = c.CASES[i]
    assert (job["n"], job["V"], job["producer"], job["method"], job["arm"]) == (
        n,
        v,
        producer,
        method,
        arm,
    )
    assert job["wall"] >= job["seconds"] > 0 and 0 < job["rss"] < 2048
    assert all(
        job[k] == v for k, v in c.identity(arm not in c.BASE or producer not in c.BASE).items()
    )
    assert [(t, p) for t in c.clocks(v) for p in c.baths(t, v)] == [
        (r["t"], r["p"]) for r in job["branches"]
    ]
    return job


def budget_arm(arm):
    # Every lift uses the published adaptive ceiling and the same block geometry.
    return "ranked" if arm == "ranked" else "joint"


def feedback_path(gates, arm, n):
    assert [r["history"] for r in gates] == list(range(1, len(gates) + 1))
    previous = None
    if arm in ("adaptive", "predict", "ranked"):
        check_feedback(gates, arm != "ranked")
    for k, r in enumerate(gates):
        assert ("feedback" in r) == (r["op"] == "mix")
        if r["op"] != "mix":
            continue
        f = r["feedback"]
        assert f["step"] == k and 0 <= f["seconds"] <= r["seconds"]
        assert 0 <= f["age"] <= 3
        lo, hi = r["off"], r["off"] + r["r"]
        assert 0 <= f["lo"] <= lo < hi <= f["hi"] <= n
        if arm == "none":
            assert not f["accepted"] and f["age"] == 0 and f["reason"] in ("cold", "disabled")
        if arm in ("joint", "instant", "drift"):
            dim = round(sqrt(f["bytes"] / 16))
            assert f["bytes"] == 16 * dim * dim and dim <= min(32, 2 ** r["w"])
            assert 0 <= f["saved"] <= 0.00500001 and f["remainder"] >= 0
            assert dim == f["filter_rank"]
            assert f["remainder"] <= f["uncompressed"] + 1e-12
            if not dim:
                assert f["saved"] == 0 and f["boundary"] is None
            else:
                assert 1 < dim and f["boundary"] in (r["left"], r["left"] + r["w"])
                assert 0 < f["boundary"] < n
            if arm == "instant":
                assert f.get("prior", 0.0) == 0.0
            if arm == "drift":
                assert not any(q.get("response") for q in r["queries"])
            if previous is None:
                assert f["age"] == 0 and f["reason"] == "cold"
            else:
                old = previous["feedback"]
                cut = previous["left"] + previous["w"]
                overlap = min(r["left"] + r["w"], cut) - max(r["left"], previous["left"])
                if overlap <= 0 or old["step"] + 1 != k or old["age"] >= 3:
                    assert f["age"] == 0 and f["reason"] in ("disjoint", "age", "intervening gate")
                else:
                    assert f["age"] == old["age"] + 1 and f["overlap"] == overlap
                    lo, hi = min(lo, old["lo"]), max(hi, old["hi"])
                    assert f["request"] <= 0.00200001
                    if "internal" in f:
                        assert arm != "instant" and old["bytes"] > 0
                        cut = old["boundary"]
                        assert f["transported_rank"] == old["filter_rank"]
                        assert (previous["left"] + previous["w"] - 1 < cut) == (r["j"] < cut)
                        if f["internal"]:
                            assert r["left"] < cut < r["left"] + r["w"]
                        else:
                            assert cut in (r["left"], r["left"] + r["w"])
                        near(f["prior"], old["saved"], 1e-7)
                    if f["reason"] == "tiny":
                        assert f["request"] < 1e-9
                    else:
                        assert 0 <= f["defect"] < 1e-8 and f["rank"] <= 4 ** r["w"]
                        assert f["accepted"] == (
                            f["residual"] < f["request"] and f["change"] <= 0.00201
                        )
                        if f["accepted"]:
                            assert f["effective_defect"] < 1e-8
            assert f["lo"] == lo and f["hi"] == hi
            assert f["accepted"] == (f["reason"] == "accepted")
        previous = r


def grade_path(job, item, trial, prep):
    p = trial["probe"]
    n, t = job["n"], trial["t"]
    own = job["method"] == "own"
    spin = [r for r in prep["A"] if r["t"] <= t]
    history = spin + item["B"] if own else []
    gates = [r for r in history + p["P"] if "defect" in r]
    feedback_path(gates, job["arm"], n)
    score = grade(item, p, prep)
    if p["status"] != "complete" or p["time"] > 12:
        score.update(status="budget", first=score["first"] or "P")
    if item["at"] > 180 or item["bt"] > 30:
        score.update(status="budget", first=score["first"] or ("A" if item["at"] > 180 else "B"))
    for suffix in ("4", ""):
        loss = [max(0, r["loss" + suffix]) for r in gates if "loss4" in r]
        score["sum_loss" + suffix] = sum(loss) if loss else ""
        score["sum_sqrt" + suffix] = sum(sqrt(x) for x in loss) if loss else ""
    matched = [r for r in spin if r["op"] == "A" and r["t"] in c.clocks(job["V"])]
    matched.extend(r for r in item["B"] if r["op"] == "endpoint" or "loss4" in r)
    matched.append(p["P"][-1])
    score.update(
        P_input_rank=item["B"][-1]["bond"],
        P_stored=max([item["B"][-1]["bond"]] + [r["bond"] for r in p["P"]]),
        P_split_rank=p["P"][-1].get("split_rank", ""),
        P_exterior_rank=p["P"][-1].get("exterior_rank", ""),
        P_work=max((r["work_rank"] for r in p["P"] if "work_rank" in r), default=""),
        P_pre_incremental=p["P"][-1].get("pre_incremental", ""),
        P_cut=p["P"][-1].get("displacement", ""),
        common_peak=max(r["error"] for r in matched) + GUARD,
        split_rank=max((r["split_rank"] for r in gates), default=""),
        exterior_rank=max((r["exterior_rank"] for r in gates), default=""),
        cut_sum=sum(r["displacement"] for r in gates),
        cut_max=max((r["displacement"] for r in gates), default=""),
        width6=sum(r["w"] == 6 for r in gates),
        trials=sum(len(r["meta"]["trials"]) for r in gates if "queries" in r),
    )
    assert score["common_peak"] <= score["peak"] + 1e-10
    return score


def published_check(summary):
    def label(r, prior):
        return tuple(
            str(r[k]).replace("joint", "adaptive") if prior else str(r[k])
            for k in ("n", "V", "t", "p", "producer", "method")
        )

    with gzip.open(c.published.ROOT / "scores.csv.gz", "rt") as f:
        old = {label(r, True): r for r in csv.DictReader(f)}
    rows = [r for r in summary if r["arm"] in c.BASE and r["producer"] in c.BASE]
    assert len(rows) == 920
    counts = {
        k: sum(str(r[k]) != old[label(r, False)][k] for r in rows)
        for k in (
            "digest",
            "peak",
            "incremental",
            "P_final",
            "max_loss4",
            "A_peak",
            "B_peak",
            "P_peak",
            "depth",
            "gates",
            "status",
        )
    }

    counts["max_delta"] = {
        k: max(abs(r[k] - float(old[label(r, False)][k])) for r in rows)
        for k in ("peak", "incremental", "P_final", "A_peak", "B_peak", "P_peak")
    }
    counts["unique_changed_mpo"] = sum(
        r["method"] == "own" and str(r["digest"]) != old[label(r, False)]["digest"] for r in rows
    )
    return counts


def decision(scores):
    arms = {}
    for arm in ACTIVE:
        paths = {
            (s["n"], s["V"], s["t"], s["p"]): s
            for s in scores
            if s["arm"] == arm and s["method"] == "own"
        }
        assert len(paths) == 184
        arms[arm] = paths
    assert all(paths.keys() == arms["adaptive"].keys() for paths in arms.values())
    ok = lambda s: s["status"] == "pass"

    def diff(before, after):
        wins = [key for key, row in arms[after].items() if ok(row) and not ok(arms[before][key])]
        losses = [key for key, row in arms[after].items() if not ok(row) and ok(arms[before][key])]
        return dict(gains=len(wins), regressions=len(losses), lost=losses)

    result = diff("adaptive", "joint")
    fields = {}
    for arm, rows in arms.items():
        status = Counter(s["status"] for s in rows.values())
        fields[arm] = dict(
            solver_s=sum(max(r["A"] for k, r in rows.items() if k[:2] == case) for case in c.CASES)
            + sum(s["B"] + s["probe"] for s in rows.values()),
            statuses=status,
            passed=status["pass"],
            first=Counter(s["first"] for s in rows.values() if s["first"]),
            low_probe=sum(ok(s) and s["loss4"] <= 1e-4 for s in rows.values()),
            low_path=sum(
                ok(s) and arms["adaptive"][key]["max_loss4"] <= 1e-4 for key, s in rows.items()
            ),
            common=sum(s["common_peak"] < LIMIT and s["status"] != "budget" for s in rows.values()),
        )
    ratio = fields["joint"]["solver_s"] / fields["adaptive"]["solver_s"]
    return dict(
        cost_ratio=ratio,
        count=184,
        arms=fields,
        **result,
        add_feedback=diff("predict", "joint"),
        add_predictor=diff("drift", "joint"),
        passed=ratio <= 3
        and result["regressions"] <= 9
        and result["gains"] - result["regressions"] >= -9,
    )


def audit(data=c.OUT, base=False, write=False):
    assert __debug__
    summary, totals, shared = [], [], {}
    for group in ("base",) if base else ("base", "joint", "controls"):
        for i, producer, method in c.jobs(group):
            n, v = c.CASES[i]
            job = read(data, i, producer, method)
            arm = job["arm"]
            own = method == "own"
            prep = job if own else read(data, i, producer, "own")
            if own:
                legacy.spin(job["A"], n, v, budget_arm(arm))
            steps = list(job["A"]) if own else []
            aa = steps[-1]["elapsed"] if own else 0.0
            bb = pp = 0.0
            for item, trial in zip(prep["branches"], job["branches"]):
                assert trial["status"] in ("complete", "budget")
                if own:
                    legacy.bath(item, n, budget_arm(arm))
                    bb += item["bt"]
                    steps.extend(item["B"])
                p = trial["probe"]
                legacy.probe(p, item, n, budget_arm(arm), own and arm != "ranked")
                pp += p["time"]
                steps.extend(p["P"])
                if p["status"] == "complete":
                    common = shared.setdefault((n, v, item["t"], item["p"]), p["P"][-1])
                    for k in ("loss4", "best4", "in4", "out4", "motion", "overlap"):
                        near(common[k], p["P"][-1][k], 2e-7)
                summary.append(
                    dict(
                        n=n,
                        V=v,
                        producer=producer,
                        arm=arm,
                        method=method,
                        rss=max(job["rss"], prep["rss"]),
                        **grade_path(job, item, trial, prep),
                    )
                )
            near(aa + bb + pp, job["seconds"], 1e-7)
            obs = sum(s.get("observer_s", 0.0) for s in steps)
            assert obs + job["seconds"] <= job["wall"] + 1e-5
            backends = Counter(
                s.get("backend", "") for s in steps if s["op"] == "mix" and "backend" in s
            )
            engines = Counter(s["engine"] for s in steps if "engine" in s)
            totals.append(
                dict(
                    n=n,
                    V=v,
                    producer=producer,
                    arm=arm,
                    method=method,
                    A=aa,
                    B=bb,
                    P=pp,
                    seconds=job["seconds"],
                    observer=obs,
                    wall=job["wall"],
                    rss=job["rss"],
                    rows=len(job["branches"]),
                    spin=json.dumps(engines, sort_keys=True),
                    channels=json.dumps(backends, sort_keys=True),
                )
            )
    assert len(summary) == (184 * 5 if base else 184 * 13 + 60)
    assert len(totals) == (40 if base else 106)
    assert len(shared) == 184
    print("Connected A", Counter((r["arm"], r["status"]) for r in summary if r["method"] == "own"))
    checks = published_check(summary)
    print("Adaptive archive discrepancies", checks)
    if not base:
        result = decision(summary)
        result["archive_discrepancies"] = checks
        for arm in ACTIVE:
            near(
                result["arms"][arm]["solver_s"],
                sum(t["seconds"] for t in totals if t["method"] == "own" and t["arm"] == arm),
                1e-7,
            )
        file = data.parent / "decision.json"
        if write:
            file.write_text(json.dumps(result, indent=2) + "\n")
            save(data.parent / "scores.csv.gz", summary)
            save(data.parent / "totals.csv", totals)
        else:
            assert json.loads(file.read_text()) == json.loads(json.dumps(result))
            for path, rows in (
                (data.parent / "scores.csv.gz", summary),
                (data.parent / "totals.csv", totals),
            ):
                with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
                    assert list(csv.DictReader(f)) == [
                        {k: str(v) for k, v in row.items()} for row in rows
                    ]
        if data.resolve() == c.OUT.resolve():
            from .warm import audit as audit_warm

            matched = audit_warm()
            with (c.ROOT / "warm.csv").open() as f:
                assert list(csv.DictReader(f)) == [
                    {k: str(v) for k, v in row.items()} for row in matched
                ]
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=c.OUT)
    p.add_argument("--base", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    audit(args.data, args.base, args.write)
