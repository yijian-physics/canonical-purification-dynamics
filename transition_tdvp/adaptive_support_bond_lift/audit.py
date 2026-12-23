"""Read-only, cross-inventory release checks. Solver execution is a separate operation."""

import gzip, json, sys
from collections import Counter
from statistics import median
from pathlib import Path
from math import sqrt
from . import pilot, timing, mesh_audit
from .mesh import HERE, sha
from .mesh_audit import close
from .isolated import audit as iso
from .scramble import audit as scramble
from .trajectory import audit as connected

PIN = "258f5a31403ea8a93bc67fad513f60f988217174"


def check_manifest(file):
    for line in file.read_text().splitlines():
        h, f = line.split()
        assert sha(HERE.parents[1] / f) == h, f


def timing_panel():
    records = json.load(gzip.open(HERE / "timing.json.gz"))
    assert [(r["rep"], r["i"], r["arm"]) for r in records] == list(timing.jobs())
    assert len(set(r["pid"] for r in records if "pid" in r)) == sum("pid" in r for r in records)
    stats = {}
    equal = {}
    scores = Counter()
    for r in records:
        arm, i, rep = r["arm"], r["i"], r["rep"]
        if "stop" in r:
            continue
        assert r["freeze"] == sha(HERE / "frozen.sha256") and r["source"] == sha(timing.__file__)
        assert tuple(r["row"]) == timing.CASES[i] and r["margin"] == 2e-6
        assert 0 < r["rss"] < 2048 and r["prep"] > 0 and r["observer"] > 0
        identity = (r["digest"], r["windows"], r["inputs"])
        assert equal.setdefault(i, identity) == identity
        m = r["solver"]
        if m["status"] == "complete":
            iso.validate_gate(m, arm, r)
        if iso.grade(m, 8, r["margin"])[0] == "pass":
            stats[i, rep, arm] = m
            scores[rep, arm] += 1
    pairs = []
    for i in range(len(timing.CASES)):
        if not all((i, h, a) in stats for h in range(2) for a in ["joint", "wide"]):
            continue
        a, b = [[stats[i, h, k] for h in range(2)] for k in ["joint", "wide"]]
        for x, y in (a, b):
            assert x["output"] == y["output"]

        def sec(ms):
            return sum(x["seconds"] for x in ms)

        pairs.append(
            dict(
                i=i,
                joint=sec(a),
                wide=sec(b),
                ratio=sec(a) / sec(b),
                rounds=[x["seconds"] / y["seconds"] for x, y in zip(a, b)],
                chosen=a[0]["chosen_r"],
                joint_error=a[0]["post"] + 2e-6,
                wide_error=b[0]["post"] + 2e-6,
                split=[x[0]["split_rank"] for x in (a, b)],
            )
        )
    rounds = [median(p["rounds"][h] for p in pairs) for h in range(2)] if pairs else []
    ratios = [p["ratio"] for p in pairs]
    passes = [[scores[h, a] for a in ("joint", "wide")] for h in range(2)]
    saved = (
        len(pairs) >= 6
        and all(x >= y - 1 for x, y in passes)
        and median(ratios) <= 0.9
        and max(rounds) < 1
    )
    return dict(
        passes=passes,
        matched=len(pairs),
        rounds=rounds,
        ratio=[min(ratios), median(ratios), max(ratios)] if pairs else [],
        total=[sum(p[k] for p in pairs) for k in ("joint", "wide")],
        pass_cost=saved,
        pairs=pairs,
    )


def calibration(rows):
    data = {tuple(r["row"]): r for r in pilot.read()}
    assert len(data) == 396
    truth = json.loads((HERE / "interior.json").read_text())
    assert len(truth) == 12 and len({tuple(r["row"]) for r in truth}) == 12
    for r in truth:
        b = data[tuple(r["row"])]
        assert b["row"][-1] == "high" and r["sha"] == b["sha"]
        assert r["rss"] < 2048 and r["oracle_defect"] < 1e-8
        close(r["best"], b["geometry"]["d"])
        close(r["pre"], b["pre"])
        close(r["train"], b["meta"]["queries"][0]["residual"])
        close(r["pre"] ** 2, r["outside"] ** 2 + r["inside"] ** 2)
        close(
            r["pre"] ** 2,
            r["delta"] ** 2 + r["train"] ** 2 + 2 * r["delta"] * r["train"] * r["cosine"],
        )
    evidence = json.loads((HERE / "ties.json").read_text())
    tied = {tuple(r["row"]): r for r in evidence}
    assert len(tied) == len(evidence)
    cases = Counter()
    rescues = [0] * 4
    tail = []
    wider = predicted = losses = feasible = 0
    for a in rows:
        n, v, t, p, group = key = tuple(a["row"])
        if group == "main":
            c = a["calls"]["current"]
            if c["post"] + a["margin"] >= 0.01:
                losses += 1
                feasible += int(a["windows"]["4"]["d"] + a["margin"] < 0.01)
        if key not in data:
            continue
        b = data[key]
        assert a["digest"] == b["sha"] and 0 < b["rss"] < 2048 and b["observer"] > 0
        assert b["meta"]["defect"] < 1e-8 and b["meta"]["r"] == n - 1
        m = a["methods"]["66" if n == 7 else "68"]
        for k in ("ci", "co", "L", "d"):
            close(a["windows"]["6"][k], b["geometry"][k])
        close(m["pre"], b["pre"])
        if abs(m["post"] - b["errors"][0]) >= 1e-8:
            # Only a separately reproduced tie at the selected hard cap
            # can explain a split discrepancy. Grade both originals.
            tie = tied.pop(key)
            assert tie["sha"] == a["digest"] and tie["rss"] < 2048
            assert tie["pilot"] == b["errors"][0] and tie["measured"] == m["post"]
            assert abs(tie["s32"] - tie["s33"]) == tie["gap"] < 1e-12
            close(tie["original_tail"], tie["alternate_tail"], 1e-12)
            for z in tie["rotations"]:
                close(z["actual"], z["tail"], 1e-12)
                assert z["gap"] < 1e-12 and z["error"] + a["margin"] >= 0.01
            assert max(abs(z["error"] - tie["observed"]) for z in tie["rotations"]) > 1e-8
            for value in (tie["pilot"], tie["measured"], tie["observed"], tie["exchange"]):
                assert value + a["margin"] >= 0.01
        else:
            close(m["post"], b["errors"][0])

        def passed(e):
            return int(e + a["margin"] < 0.01)

        for k, e in zip(
            ("current", "best", "pre", "cut"),
            (a["calls"]["current"]["post"], b["geometry"]["d"], b["pre"], b["errors"][0]),
        ):
            cases[group, n, k] += passed(e)
        if group != "main":
            continue
        use = a["calls"]["current"]["training"] >= 0.01
        predicted += passed(b["errors"][0] if use else a["calls"]["current"]["post"])
        wider += use
        if passed(b["pre"]) and not passed(b["errors"][0]):
            tail.append(b["tail32"])
            assert len(b["extra_s"]) == len(b["errors"]) - 1 == 4
            close(max(b["tails"]), b["tail32"])
            for j, e in enumerate(b["errors"][1:]):
                rescues[j] += passed(e)
    count = lambda g, n: [cases[g, n, k] for k in ("current", "best", "pre", "cut")]
    result = dict(
        n7=count("main", 7),
        n9=count("main", 9),
        interiors=count("high", 7),
        pilot_losses=len(tail),
        tail=sum(x > 0.01 for x in tail),
        recovered=rescues,
        misses=losses,
        feasible=feasible,
        trigger_predicted=predicted,
        trigger_wide=wider,
        seconds=sum(r["solver"] for r in data.values()),
        refactor=sum(sum(r["extra_s"]) for r in data.values()),
        observer=sum(r["observer"] for r in data.values()),
    )
    assert not tied
    result["split_discrepancies"] = len(evidence)
    result["maximum_difference"] = max(abs(r["pilot"] - r["measured"]) for r in evidence)
    assert result["n7"] == [58, 157, 144, 136] and result["n9"] == [56, 117, 116, 103]
    assert result["interiors"] == [0, 9, 0, 0] and result["tail"] == 16 and len(tail) == 21
    assert rescues == [8, 14, 18, 21] and losses == 325 and feasible == 8
    return result


def supporting(rows):
    # Same decision tolerances throughout. Inspect disagreements without feeding them back.
    small = Counter()
    primary = [r for r in rows if r["row"][-1] == "main" and r["row"][0] in [7, 9]]
    for a in primary:
        n = a["row"][0]
        arms = {**a["calls"], **a["methods"]}
        if n == 7:
            arms["68"] = arms["66"]

        def ok(k):
            return iso.grade(arms[k], 4 if n == 7 else 8, a["margin"])[0] == "pass"

        j = arms["joint"]
        if ok("joint"):
            small["joint"] += 1
            small["width_sufficient"] += int(ok("width") and not ok("current"))
            small["halo_fixed_cap"] += int(ok("68") and not ok("66"))
            small["rank_rescue"] += int(not ok("width"))
            small["support_rescue"] += int(not ok("rank") and j["width"] == 6)
            small["combined_vs_66"] += int(not ok("66") and j["chosen_r"] == 8)
            small["smaller_than_wide"] += int(
                ok("wide") and j["split_rank"] < arms["wide"]["split_rank"]
            )
        small["common"] += ok("wide") and ok("joint")
        small["short"] += j["chosen_r"] < min(8, n - 1)
        small["any_raise"] += any(c["cap"] > 32 for c in j["cuts"])
        small["joint_retry"] += len(j["trials"]) > 1
        small["rejected"] += len(j["trials"]) - 1
        small["seconds_rejected"] += j["bill"]["rejected_s"]
    return dict(small)


def audit(write=False):
    assert __debug__
    check_manifest(HERE / "frozen.sha256")
    for d in [
        "adaptive_local_lift/frozen",
        "adaptive_local_lift/revision",
        "rank_controlled_siip/frozen",
        "cmi_loss_complexity/frozen",
        "context_corrected_lift/frozen",
        "context_corrected_lift/revision",
        "context_corrected_lift/distribution",
    ]:
        check_manifest(HERE.parent / (d + ".sha256"))
    a = iso.audit()
    raw = iso.load()
    calibration_result = calibration(raw)
    effects = supporting(raw)
    ct = connected.decision(connected.audit(write=False))
    assert ct == json.loads((HERE / "trajectory/decision.json").read_text())
    b = scramble.audit()
    costs = timing_panel()
    meshes = mesh_audit.audit()
    g = a["groups"]
    gain = g["large"]["joint"]["pass"] - g["large"]["wide"]["pass"]
    panel = {
        k: [g[k][a]["pass"] for a in ["current", "joint", "ranked"]]
        for k in ("main", "low_main", "high", "fresh")
    }
    panel["connected"] = [ct["arms"][a]["passed"] for a in ["46", "joint", "ranked"]]
    panel["B"] = [b[k] for k in ["current", "joint", "ranked"]]
    release = dict(
        isolated=a["criteria"]["passed"],
        connected=ct["passed"]
        and ct["count"] == 184
        and ct["regressions"] <= 9
        and ct["gains"] - ct["regressions"] >= -9,
        scramble=b["gate"],
        cost=costs["pass_cost"] or gain >= 6,
        distinct=effects["rank_rescue"] > 0 and effects["support_rescue"] > 0,
    )
    report = dict(
        base=PIN,
        policy=sha(HERE / "solver.py"),
        inventories=panel,
        criteria=release,
        passes_numeric_gates=all(release.values()),
        pilot=calibration_result,
        comparison=effects,
        mesh_factors=sum(x["factors"] for x in meshes),
        joint_minus_wide=gain,
        paired=costs,
    )
    text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if write:
        (HERE / "decision.json").write_text(text)
    else:
        assert (HERE / "decision.json").read_text() == text
    print(panel, release)
    return report


if __name__ == "__main__":
    audit("--write" in sys.argv)
