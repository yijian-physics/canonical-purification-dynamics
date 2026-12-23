"""Recompute connected grades, policy boundaries, clock inventory and resource use."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from . import campaign as c
from ...context_corrected_lift.trajectory.audit import grade, near, check_feedback
from ...adaptive_spatial_siip.crossing import save

LIMIT = 0.01
GUARD = 2e-6


# The first ranked-only job preceded a patch to the lift factory. Rebuild its source.
def first_driver():
    source = Path(c.__file__).read_text()
    start = source.index("    with (\n")
    stop = source.index("        return sim.trial", start)
    v = (
        source[:start]
        + """    with patch.multiple(
        sim,
        identity=ident,
        clocks=times,
        BASE=("ranked",),
        PRIMARY=PRIMARY,
        create=create,
        lift_step=lift_step,
    ):
"""
        + source[stop:]
    )
    return c.sha(v.encode())


def times(arm, v):
    return c.clocks(v)[:3] if arm in c.CONTROLS else c.clocks(v)


def read(data, i, producer, method):
    name = data / f"{i}-{producer}-{method}.json.gz"
    with gzip.open(name, "rt") as f:
        run = json.load(f)
    n, v = c.CASES[i]
    arm = producer if method in ("own", "cold") else method
    assert (run["n"], run["V"], run["producer"], run["method"], run["arm"]) == (
        n,
        v,
        producer,
        method,
        arm,
    )
    assert run["wall"] >= run["seconds"] > 0 and 0 < run["rss"] < 2048
    ident = c.identity(producer not in c.BASE or arm not in c.BASE)
    if (i, producer, method) == (0, "ranked", "own") and run["driver"] == first_driver():
        ident["driver"] = first_driver()
    assert all(run[k] == ident[k] for k in ident)
    assert [(t, p) for t in times(producer, v) for p in c.baths(t, v)] == [
        (r["t"], r["p"]) for r in run["branches"]
    ]
    return run


def cap(arm):
    return 128 if arm in ("rank", "wide", "joint") else 32


def check_cuts(m, arm):
    tiers = (32, 48, 64, 80, 128)
    for z in m["cuts"]:
        assert z["rank"] == min(z["natural"], z["cap"])
        assert z["full"] >= z["natural"] >= 1 and z["discard"] >= 0
        tails = z["tails"]
        assert len(tails) == len(tiers) and min(tails) >= 0 and tails == sorted(tails, reverse=True)
        if arm in ("joint", "rank"):
            target = next((k for k, tail in zip(tiers, tails) if tail <= z["allowance"]), 128)
            assert target == z["cap"]
        else:
            assert z["cap"] == cap(arm)
        if z["rank"] in tiers:
            near(z["discard"], tails[tiers.index(z["rank"])])


def verify_gate(r, n, arm):
    m = r["meta"]
    w = r["w"]
    j, d = r["j"], r["d"]
    assert (m["left"], m["width"], m["rank"]) == (r["left"], w, r["bond"])
    assert r["work_rank"] >= 1 and 0 <= r["defect"] < 1e-8
    assert r["history"] == r["bill"]["gates"]
    assert 1 <= r["split_rank"] <= cap(arm)
    assert r["bond"] <= max(r["split_rank"], r["exterior_rank"])
    assert 0 <= r["cut"] <= 1
    near(r["displacement"], r["cut_distance"], 1e-8)
    near(r["displacement"] ** 2, r["cut"] + (1 - np.sqrt(1 - r["cut"])) ** 2)
    assert abs(r["error"] - r["before_cut"]) <= r["displacement"] + 1e-8
    assert abs(r["incremental"] - r["pre_incremental"]) <= r["displacement"] + 1e-8
    assert abs(r["actual"] - r["before_cut"]) <= r["before"] + 1.0e-8
    if arm != "46":
        cuts = m["cuts"]
        check_cuts(m, arm)
        assert len(cuts) == w - 1
        assert all(0 < z["rank"] <= min(z["full"], cap(arm)) for z in cuts)
        assert max([1] + [z["rank"] for z in cuts]) == r["split_rank"]
        near(sum(z["discard"] ** 2 for z in cuts), r["cut"])
    if r["op"] != "mix":
        assert (r["left"], w) == (j, d) and r["actual"] < 1e-9
        return
    assert w in (4, 6) and w < n and r["left"] == c.core.geometry(n, j, d, w, w)[0]
    for k, base in zip(("loss", "best", "inc", "out"), ("loss", "best", "in", "out")):
        near(r[k], r[base + str(w)])
    assert r["actual"] + 1e-7 >= r["best"]
    assert r["off"] == min(q["off"] for q in r["queries"])
    assert r["off"] + r["r"] == max(q["off"] + q["r"] for q in r["queries"])
    assert r["r"] <= min(n - 1, 8) and r["picked"] <= r["r"]
    proposals = m.get("trials", [])
    for q in r["queries"] + proposals:
        a, b = q["left"], q["off"]
        if q.get("reason") == "workspace":
            assert 0 <= b <= a <= j < j + d <= a + q["w"] <= b + q["r"] <= n
            assert q["estimated_bytes"] > 1024**3
            continue
        assert r["off"] <= b <= a <= j < j + d <= a + q["w"] <= b + q["r"] <= r["off"] + r["r"] <= n
        assert q["w"] in (4, 6) and a == c.core.geometry(n, j, d, q["w"], q["w"])[0]
        assert ("loss" + str(q["w"])) in r
        if "defect" in q:
            assert 0 <= q["defect"] < 1e-8
    if arm != "46":
        selected = [t for t in proposals if t["selected"]]
        assert len(selected) == 1 and (selected[0]["w"], selected[0]["r"]) == (w, r["picked"])
        assert all(t["seconds"] >= 0 for t in proposals)
        assert sum(t["seconds"] for t in proposals) <= r["seconds"]
        assert 1 <= len(proposals) <= 4
        assert len(set((t["w"], t["r"]) for t in proposals)) == len(proposals)
        for t in proposals:
            if t["reason"] == "workspace":
                assert not t["selected"]
                continue
            context = next(
                q
                for q in r["queries"]
                if (q["w"], q["off"], q["r"]) == (t["w"], t["off"], t["r"]) and "residual" in q
            )
            near(context["residual"], t["residual"])
            near(t["check"], max(t["physical"], t["reference"]))
        if arm == "trigger":
            assert proposals[0]["w"] == 4
            if n > 6:
                assert (len(proposals) > 1) == (proposals[0]["residual"] >= 0.01)
    if arm in ("46", "rank", "44", "66", "68", "wide"):
        pair = {"rank": "46", "wide": "68"}.get(arm, arm)
        assert (w, r["picked"]) == tuple(min(n - 1, int(v)) for v in pair)


def verify(r, n, arm):
    assert 0 <= r["error"] <= 2.0001 and 0 <= r["norm_drift"] < 1.0e-8
    if "defect" in r:
        verify_gate(r, n, arm)
    if "loss4" in r:
        assert r["op"] == "mix" and -1e-9 <= r["overlap"] <= 1 + 1e-9
        for width in ("4", "6") if n > 6 else ("4",):
            loss = r["loss" + width]
            near(loss, r["in" + width] - r["out" + width])
            assert loss >= -1e-10 and 0 <= r["best" + width] <= np.sqrt(max(loss, 0)) + 1.0e-7


def spin(rows, n, v, arm):
    assert rows[0]["t"] == 0 and rows[0]["error"] < 1.0e-10
    assert all(a["elapsed"] <= b["elapsed"] for a, b in zip(rows, rows[1:]))
    for r in rows:
        verify(r, n, arm)
    if arm == "ranked":
        assert all(a["t"] < b["t"] for a, b in zip(rows, rows[1:]))
        if rows[-1]["status"] == "complete":
            assert set(times(arm, v)) <= {r["t"] for r in rows}
        near(rows[-1]["elapsed"], rows[-1]["seconds"])
        return
    seq = iter(rows[1:])
    for t, h, _ in c.lift.grid(times(arm, v), 0.05):
        for k, op in enumerate(c.lift.strang(n, v, h)):
            r = next(seq)
            assert (r["t"], r["idx"], r["h"], r["op"], r["j"], r["d"], r["arg"]) == (
                t,
                k,
                h,
                op.kind,
                op.j,
                op.width,
                op.arg,
            )
            if r["elapsed"] > 180:
                assert r["status"] == "budget" and next(seq, None) is None
                return
        z = next(seq)
        assert z["idx"] == -1 and z["op"] == "A" and z["t"] == t
        assert abs(z["error"] - r["error"]) <= z["split"] + 1e-8
    assert next(seq, None) is None and rows[-1]["status"] == "complete"


def bath(entry, n, arm):
    rows = entry["B"]
    assert rows[-1]["layer_status"] == "complete" and rows[-1]["op"] == "endpoint"
    assert rows[-1]["elapsed"] == entry["bt"] <= 30.0
    for r in rows:
        verify(r, n, arm)
    p = entry["p"]
    finished = [r for r in rows if "loss4" in r]
    assert [r["j"] for r in finished] == (list(range(0, n - 1, 2)) if p else [])
    for r in finished:
        if arm == "ranked":
            near(r["arg"], p)
            near(r["u"], 9.0 if p == 0.5 else -0.5 * np.log1p(-2 * min(p, 1 - p)))
            group = [q for q in rows[:-1] if q["idx"] == r["idx"]]
            assert [q["sub"] for q in group] == list(range(len(group)))
            assert group[-1]["final"] and group[0]["u"] == 0.0
        else:
            near(r["arg"], min(p, 1 - p))
    if arm != "ranked":
        assert [r["op"] for r in rows[:-1]] == (
            (["w", "mix"] if p > 0.5 else ["mix"]) * (n // 2) if p else []
        )


def probe(entry, prep, n, arm, warm):
    rows = entry["P"]
    assert entry["history"] == warm and entry["digest"] == prep["digest"]
    assert entry["conversion"] < 1.0e-8 and entry["off_domain"] == (
        arm == "ranked" and entry["skew"] > 1.0e-7
    )
    near(entry["input_error"], prep["B"][-1]["error"])
    for r in rows:
        assert r["j"] == n // 2 - 1 and r["d"] == 2 and 0 <= r["incremental"] <= 2.0001
        near(r["arg"], -0.5 * np.expm1(-0.25))
        verify(r, n, arm)
    if arm == "ranked":
        assert [s["sub"] for s in rows] == list(range(len(rows))) and rows[0]["u"] == 0
        near(rows[0]["error"], entry["input_error"])
        near(rows[0]["incremental"], entry["inc_gap"])
        if entry["status"] == "complete":
            assert rows[-1]["final"]
            near(rows[-1]["u"], 0.125)
    else:
        assert len(rows) == 1
    assert entry["time"] >= rows[-1]["seconds"] and (
        entry["time"] <= 12 or entry["status"] != "complete"
    )


def grade_path(job, item, trial, prepare):
    p = trial["probe"]
    own = job["method"] == "own"
    arm = job["arm"]
    t = trial["t"]
    history = [r for r in prepare["A"] if r["t"] <= t] + item["B"] if own else []
    used = [r for r in history + p["P"] if "defect" in r]
    check_feedback(used, arm != "ranked")
    if used:
        assert [r["history"] for r in used] == list(range(1, len(used) + 1))
    score = grade(item, p, prepare)
    if p["status"] != "complete" or p["time"] > 12:
        score.update(status="budget", first=score["first"] or "P")
    if own and item["at"] > 180:
        score.update(status="budget", first=score["first"] or "A")
    if arm != "ranked":
        for suffix in ("4", ""):
            losses = [max(0, r["loss" + suffix]) for r in used if "loss4" in r]
            score.update(
                {f"sum_loss{suffix}": sum(losses), f"sum_sqrt{suffix}": sum(np.sqrt(losses))}
            )
    else:
        score.update(sum_loss4="", sum_loss="", sum_sqrt4="", sum_sqrt="")
    # Matched physical clocks. Exclude subexposures, inserted flips and split-only prefixes.
    endpoints = [
        r
        for r in prepare["A"]
        if r["t"] <= t and r["op"] == "A" and r["t"] in c.clocks(prepare["V"])
    ]
    endpoints += [r for r in item["B"] if r["op"] == "endpoint" or "loss4" in r]
    endpoints.append(p["P"][-1])
    score.update(
        P_input_rank=item["B"][-1]["bond"],
        P_stored=max([item["B"][-1]["bond"]] + [r["bond"] for r in p["P"]]),
        P_split_rank=p["P"][-1].get("split_rank", ""),
        P_exterior_rank=p["P"][-1].get("exterior_rank", ""),
        P_work=max([r["work_rank"] for r in p["P"] if "work_rank" in r], default=""),
        P_pre_incremental=p["P"][-1].get("pre_incremental", ""),
        P_cut=p["P"][-1].get("displacement", ""),
        common_peak=max(r["error"] for r in endpoints) + GUARD,
        split_rank=max([r["split_rank"] for r in used], default=""),
        exterior_rank=max([r["exterior_rank"] for r in used], default=""),
        cut_sum=sum(r["displacement"] for r in used),
        cut_max=max([r["displacement"] for r in used], default=""),
        width6=sum(r["w"] == 6 for r in used),
        trials=sum(len(r["meta"].get("trials", [1])) for r in used if "queries" in r),
    )
    return score


def published_check(summary):
    def key(r):
        return tuple(
            str(r[k]).replace("combined", "46") for k in ("n", "V", "t", "p", "producer", "method")
        )

    path = Path(c.sim.__file__).parent / "revision" / "scores.csv.gz"
    with gzip.open(path, "rt") as f:
        old = {key(r): r for r in csv.DictReader(f)}
    rows = [r for r in summary if r["arm"] in c.BASE and r["producer"] in c.BASE]
    assert len(rows) == 920
    fields = (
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
    return {k: sum(str(r[k]) != old[key(r)][k] for r in rows) for k in fields}


def decision(scores):
    arms = {}
    for arm in c.PRIMARY:
        own = {
            (s["n"], s["V"], s["t"], s["p"]): s
            for s in scores
            if s["arm"] == arm and s["method"] == "own"
        }
        assert len(own) == 184
        arms[arm] = own
    assert arms["joint"].keys() == arms["46"].keys()
    gains, regressions = [], []
    for k, row in arms["joint"].items():
        old = arms["46"][k]["status"] == "pass"
        new = row["status"] == "pass"
        if old != new:
            (regressions if old else gains).append(k)
    fields = {}
    for arm, rows in arms.items():
        statuses = Counter(r["status"] for r in rows.values())
        fields[arm] = dict(
            statuses=statuses,
            passed=statuses["pass"],
            first=Counter(r["first"] for r in rows.values() if r["first"]),
            low_probe=sum(r["status"] == "pass" and r["loss4"] <= 1.0e-4 for r in rows.values()),
        )
    return dict(
        count=184,
        arms=fields,
        gains=len(gains),
        regressions=len(regressions),
        lost=regressions,
        passed=len(regressions) <= 0.05 * 184 and len(gains) - len(regressions) >= -0.05 * 184,
    )


def audit(data=c.OUT, base=False, write=True):
    assert __debug__
    summary = []
    totals = []
    shared = {}
    for group in ["base"] if base else ["base", "joint", "controls"]:
        for i, producer, method in c.jobs(group):
            n, v = c.CASES[i]
            job = read(data, i, producer, method)
            arm = job["arm"]
            own = method == "own"
            prep = job if own else read(data, i, producer, "own")
            if own:
                spin(job["A"], n, v, arm)
            steps = list(job["A"]) if own else []
            aa = job["A"][-1]["elapsed"] if own else 0.0
            bb = pp = 0.0
            for item, trial in zip(prep["branches"], job["branches"]):
                assert trial["status"] in ("complete", "budget")
                if own:
                    bath(item, n, arm)
                    bb += item["bt"]
                    steps.extend(item["B"])
                p = trial["probe"]
                probe(p, item, n, arm, own and arm != "ranked")
                pp += p["time"]
                steps.extend(p["P"])
                common = shared.setdefault((n, v, item["t"], item["p"]), p["P"][-1])
                if p["status"] == "complete":
                    for k in ("loss4", "best4", "in4", "out4", "motion", "overlap"):
                        near(common[k], p["P"][-1][k], 2e-7)
                score = grade_path(job, item, trial, prep)
                summary.append(
                    dict(
                        n=n,
                        V=v,
                        producer=producer,
                        arm=arm,
                        method=method,
                        rss=max(job["rss"], prep["rss"]),
                        **score,
                    )
                )
            near(aa + bb + pp, job["seconds"], 1e-7)
            obs = sum(s.get("observer_s", 0.0) for s in steps)
            assert obs + job["seconds"] <= job["wall"] + 1e-5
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
                )
            )
    assert len(summary) == (184 * 5 if base else 184 * 11 + 15 * 7)
    assert len(totals) == (40 if base else 88 + 7)
    print("Connected A", Counter((r["arm"], r["status"]) for r in summary if r["method"] == "own"))
    print("Baseline discrepancies vs revision", published_check(summary))
    if not base:
        result = decision(summary)
        print("Connected decision", result)
        if write:
            (data.parent / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
            save(data.parent / "scores.csv.gz", summary)
            save(data.parent / "totals.csv", totals)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=c.OUT, type=Path)
    parser.add_argument("--base", action="store_true")
    args = parser.parse_args()
    audit(args.data, args.base)
