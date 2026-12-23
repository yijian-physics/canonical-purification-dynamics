"""Reconstruct the isolated Test A comparisons, including charged failed attempts."""

import argparse
import csv
import gzip
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from .campaign import HERE, archive, old, prev
from . import campaign, validate
from ...predictor_drift_lift.isolated.analysis import contrast, inventory, ok, tally
from ...adaptive_support_bond_lift.isolated.audit import packed

CALLS = HERE / "calls.jsonl.gz"
FRESH = ("previous", "sweep", "ranked")
SOURCES = ("adaptive_archive", "joint_archive", "ranked_archive")
ORDER = SOURCES + FRESH


def identity(arm):
    return (validate if arm == "sweep" else campaign).identity(arm)


def context(r, m):
    """Check the mass diagnostic and resource override against logged queries."""
    n = r["row"][0]
    trials = m["trials"]
    for i, t in enumerate(trials):
        if t["reason"] == "workspace":
            continue
        a = next(q for q in m["queries"] if "defect" in q and (q["w"], q["r"]) == (t["w"], t["r"]))
        columns = a["elements"] // 4 ** t["r"]
        assert abs(t["deficit"] - abs(a["mass"] - 1)) < 1e-15
        assert ("mass_risk" in t) == (t["w"] == t["r"] == 6 and n > 7)
        if "mass_risk" in t:
            assert abs(t["mass_risk"] - (2 * t["deficit"]) ** 0.5) < 1e-14
        if "direct_bytes" in t:
            assert t["w"] == t["r"] == 4 and n >= 7 and columns >= 128
            if t["direct_bytes"] <= 1024**3:
                assert i + 1 < len(trials)
                assert trials[i + 1]["w"] == trials[i + 1]["r"] == 6
        if t.get("halo_cost_limit"):
            assert columns > 64 and i == len(trials) - 1 and t["w"] == t["r"] == 6
        elif t.get("mass_risk", 0) > 0.003 and (6, 8) not in [(p["w"], p["r"]) for p in trials[:i]]:
            assert i + 1 < len(trials)
            assert (trials[i + 1]["w"], trials[i + 1]["r"]) == (6, 8)


def load():
    with gzip.open(CALLS, "rt") as f:
        return [json.loads(line) for line in f]


def collect(folder, count):
    return [{arm: old.read(folder / arm / f"{i}.json.gz") for arm in FRESH} for i in range(count)]


def observe(r, name, m):
    arm = "ranked" if name.startswith("ranked") else name
    stage = "archive" if name in SOURCES else "rerun"
    # The predecessor scorer checks the pre-cut lower bound, all attempted
    # queries, rollback charges, TT-SVD decisions, stored and inherited bonds.
    s = archive.score(r, stage, arm, m)
    s["arm"] = name
    if name.startswith("ranked"):
        return s
    if "pre" in s:
        q = m["queries"][0]
        s["first_w"] = q["w"]
        s["first_r"] = q["r"]
        s["balance"] = q.get("response", {}).get("balance")
        six = next((t for t in m["trials"] if t["w"] == t["r"] == 6 and "deficit" in t), None)
        if six is not None:
            s["six_mass_risk"] = (2 * six["deficit"]) ** 0.5
            s["six_residual"] = six["residual"]
            s["six_check"] = six["check"]
            s["six_trigger"] = max(six["residual"], 8 * six["check"], 15 * six["deficit"])
        if name == "sweep":
            context(r, m)
            s["resource_stop"] = any(t.get("halo_cost_limit", False) for t in m["trials"])
            s["resource_skip"] = any(t.get("direct_bytes", 1e40) <= 1024**3 for t in m["trials"])
        s["cold"] = m["feedback"]["reason"] == "cold"
        assert s["cold"]
    return s


def check_record(r, call, arm, source):
    assert call["arm"] == arm and call["source"] == source
    for key in ("i", "row", "seed", "digest", "margin", "windows", "inputs"):
        assert call[key] == r[key], key
    assert call["rss"] < 2048 and call["cost"] > 0 and call["observer"] > 0
    method = call["method"]
    assert len(method["output"]) == 64 and method["rss"] <= call["rss"]
    return observe(r, arm, method)


def check(r, row, sources):
    assert set(row) == set(FRESH)
    for w in r["windows"].values():
        assert abs(w["L"] - w["ci"] + w["co"]) < 1e-9
        assert 0 <= w["d"] and w["d"] ** 2 <= w["L"] + 1e-8
    scores = {
        "adaptive_archive": observe(r, "adaptive_archive", r["calls"]["adaptive"]),
        "joint_archive": observe(r, "joint_archive", r["auto"]["calls"]["joint"]),
        "ranked_archive": observe(r, "ranked_archive", r["calls"]["ranked"]),
    }
    scores.update({arm: check_record(r, row[arm], arm, sources[arm]) for arm in FRESH})
    return scores


def geometry(x):
    if "pre" not in x:
        return "stopped"
    return f"{x['width']}/{x['chosen_r']}"


def drop(v):
    return geometry(v["adaptive_archive"]) == "6/8" and geometry(v["joint_archive"]) == "6/6"


def changed(v):
    return ok(v["adaptive_archive"]) and not ok(v["joint_archive"])


def facts(group, arm):
    panel = [v[arm] for v in group]
    summary = tally([dict(x, arm="ranked") for x in panel] if arm.startswith("ranked") else panel)
    summary["status"] = Counter(x["status"] for x in panel)
    return summary


def criteria(stats):
    main = stats["groups"]["main"]
    p = stats["paired"]["main"]
    return dict(
        low=stats["groups"]["low_main"]["sweep"]["pass"] == 68,
        coverage=p["net"] >= -0.02 * 576,
        losses=p["losses"] <= 0.03 * 576,
        cost=main["sweep"]["total_s"] <= 3 * main["previous"]["total_s"],
    )


def summarize(records, runs, scores):
    groups = defaultdict(list)
    for r, v in zip(records, scores):
        for key in inventory(r, archive.eligible(r)):
            groups[key].append(v)
        if (
            r["row"][-1] == "main"
            and geometry(v["previous"]) == "6/6"
            and geometry(v["sweep"]) == "6/8"
        ):
            groups["widened"].append(v)
        if r["row"][-1] == "main" and drop(v):
            groups["lost_context"].append(v)
            if changed(v):
                groups["old_regressions"].append(v)
    assert [len(groups[k]) for k in ("main", "low_main", "lost_context", "old_regressions")] == [
        576,
        68,
        47,
        8,
    ]
    stats = dict(
        cases=len(records),
        fresh_calls=len(runs) * len(FRESH),
        rss=max(row[arm]["rss"] for row in runs for arm in FRESH),
        preparation_s={a: sum(v[a]["cost"] for v in runs) for a in FRESH},
        observer_s={a: sum(v[a]["observer"] for v in runs) for a in FRESH},
        groups={k: {arm: facts(g, arm) for arm in ORDER} for k, g in groups.items()},
        paired={k: contrast([(v["previous"], v["sweep"]) for v in g]) for k, g in groups.items()},
        changed_proposals=[
            {
                k: row[k]
                for k in (
                    "i",
                    "n",
                    "v",
                    "t",
                    "p",
                    "six_mass_risk",
                    "six_trigger",
                    "peak",
                    "pre",
                    "training",
                    "chosen_r",
                    "seconds",
                    "reason",
                )
                if k in row
            }
            for v in scores
            if geometry(v["previous"]) != geometry(v["sweep"])
            for row in (v["sweep"],)
        ],
        transitions={},
        regressions=[],
    )
    for v in groups["main"]:
        u, w = v["previous"], v["sweep"]
        transition = geometry(u) + " to " + geometry(w)
        counts = stats["transitions"].setdefault(transition, Counter())
        counts["n"] += 1
        counts["gains"] += not ok(u) and ok(w)
        counts["losses"] += ok(u) and not ok(w)
        if ok(u) and not ok(w):
            stats["regressions"].append(
                dict(i=u["i"], why=w["reason"], geometry=transition, prior=u["peak"], now=w["peak"])
            )
    for arm, base in (("previous", "joint_archive"), ("ranked", "ranked_archive")):
        pairs = [(v[base], v[arm]) for v in scores]
        eligible = [(u, w) for u, w in pairs if u["endpoint"] == w["endpoint"] == 0.125]
        stats[arm + "_replication"] = dict(
            status_changes=sum(u["status"] != w["status"] for u, w in pairs),
            identical_exports=sum(u["output"] == w["output"] for u, w in pairs),
            both_complete=len(eligible),
            max_error_difference=max(
                (abs(u["last"] - w["last"]) for u, w in eligible), default=None
            ),
        )
    stats["criteria"] = criteria(stats)
    stats["criteria"]["passed"] = all(stats["criteria"].values())
    return stats


def serialize(scores):
    rows = [q[arm] for q in scores for arm in ORDER]
    file = io.StringIO()
    w = csv.DictWriter(
        file, fieldnames=sorted(set().union(*(s.keys() for s in rows))), lineterminator="\n"
    )
    w.writeheader()
    w.writerows(rows)
    return file.getvalue()


def audit(pack=None):
    assert __debug__
    # The archive is immutable. Rehashing it here prevents accidental changes
    # from silently altering either the rerun inputs or the historical columns.
    dist = prev.HERE.parent / "distribution.sha256"
    expected = {f: h for h, f in (line.split() for line in dist.read_text().splitlines())}
    assert (
        old.sha(archive.CALLS.read_bytes())
        == expected[str(archive.CALLS.relative_to(HERE.parents[2]))]
    )
    for line in (HERE.parent / "cold.sha256").read_text().splitlines():
        h, path = line.split()
        assert old.sha((HERE.parents[2] / path).read_bytes()) == h, path
    records = archive.load()
    jobs = list(prev.inventory())
    runs = collect(pack, len(records)) if pack else load()
    assert len(records) == len(runs) == len(set(jobs)) == len(jobs) == 902
    sources = {arm: identity(arm) for arm in FRESH}
    scores = []
    for i, (rec, row, job) in enumerate(zip(records, runs, jobs)):
        assert (tuple(rec["row"]), rec["seed"]) == job and rec["i"] == i
        try:
            scores.append(check(rec, row, sources))
        except Exception as ex:
            raise ValueError((i, job)) from ex
    result = summarize(records, runs, scores)
    report = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    table = serialize(scores)
    if pack:
        CALLS.write_bytes(
            packed(
                "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in runs)
            )
        )
        (HERE / "scores.csv.gz").write_bytes(packed(table))
        (HERE / "summary.json").write_text(report)
    else:
        assert gzip.decompress((HERE / "scores.csv.gz").read_bytes()).decode() == table
        assert (HERE / "summary.json").read_text() == report
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path)
    report = audit(parser.parse_args().pack)
    print("A isolated", report["cases"], report["fresh_calls"], report["criteria"])
    for k in ["main", "low_main", "old_regressions", "high", "fresh", "holdout"]:
        print(k, {a: report["groups"][k][a]["pass"] for a in ORDER})
