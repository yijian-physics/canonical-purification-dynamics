"""Read all attempted isolated A calls. Rebuild guards, pairing and transfer decisions."""

import argparse, csv, gzip, io, json, math
from pathlib import Path
from . import baseline, campaign
from .baseline import HERE, base, old, prev
from ...adaptive_support_bond_lift.isolated.audit import assess as prior_score, near, packed

CALLS = HERE / "calls.jsonl.gz"


def eligible(r):
    return (
        r["row"][-1] == "holdout"
        and r["windows"]["6"]["d"] + r["margin"] < 0.01
        and r["inputs"]["motion"] >= 0.02
        and r["inputs"]["overlap"] > 0.0001
    )


def check_case(r, i, job, digest, source, parent):
    row = tuple(r["row"])
    assert (row, r["seed"]) == job and i == r["i"]
    assert len(r["digest"]) == 64 and (digest is None or digest == r["digest"])
    assert r["source"] == source and r["parent"] == parent
    n = row[0]
    assert 0 < r["rss"] < 2048 and r["prep"] > 0 and r["observer"] > 0
    assert len(r["profile"]["input"]) == len(r["profile"]["before"]) == n - 1
    x = r["inputs"]
    assert max(r["profile"]["input"]) == x["bond"]
    radius = x["radius"]
    expected = (
        4e-6 + (2 * radius + radius**2) * (math.sqrt(old.Q) + math.sqrt(1 - old.Q))
        if row[-1] == "join"
        else 2e-6
    )
    near(r["margin"], expected, 1e-13)
    assert set(r["windows"]) == ({"2", "4", "6"} if n > 9 else {"4", "6"} if n > 5 else {"4"})
    for key, v in r["windows"].items():
        w = int(key)
        assert v["w"] == w and v["left"] == n // 2 - w // 2
        near(v["ci"] - v["co"], v["L"])
        assert v["d"] >= 0 and v["d"] ** 2 <= v["L"] + 1e-8
    assert set(r["calls"]) == {"adaptive", "ranked"}
    assert ("fixed" in r) == campaign.ablate(row)


def observer(gauge, windows, fixed):
    assert gauge["shape"][1] == 4 and gauge["shape"][0] <= 4
    assert max(gauge[k] for k in ("gauge", "isometry", "optimal_defect")) < 1e-8
    near(gauge["best"], windows["6"]["d"], 1e-8)
    near(gauge["optimal_exact"], windows["6"]["d"], 1e-8)
    ext = gauge["exterior"]
    near(math.hypot(ext, gauge["optimal_residual"]), gauge["best"], 1e-8)
    c = gauge["response"]
    assert 0 < c["strict_support"] <= c["support"] <= 64
    assert c["relative_ridge"] == 1e-8 and 1 <= c["condition"] <= c["sylvester_condition"] + 1e-7
    for k in ["threshold_shift", "regularized_shift", "near_null", "null_rhs"]:
        assert c[k] >= 0 and math.isfinite(c[k])
    for q in fixed["joint"]["queries"]:
        if q.get("response"):
            near(c["condition"], q["response"]["condition"], c["condition"] * 1e-7)
            near(c["near_null"], q["response"]["near_null"], 1e-7)
            near(c["null_rhs"], q["response"]["null_rhs"], 1e-8)
    for arm in ("adaptive", "joint"):
        r = gauge[arm]
        assert 0 < r["fit_s"] < gauge["seconds"]
        for key in ("pre", "training", "numerical"):
            near(r[key], fixed[arm][key], 1e-8)
        near(r["training"], r["training_log"])
        near(r["pre"] - gauge["best"], r["excess"], 1e-8)
        near(r["target"], math.hypot(r["projected"], ext))
        near(r["numerical"] ** 2, r["target"] ** 2 + r["training"] ** 2 + r["cross"])
        near(r["pre"], math.hypot(r["inside"], r["missed"]), 1e-8)
        assert r["outside_input"] < 1e-8 and r["defect"] < 1e-8
        near(r["outside"], r["missed"], 1e-8)
        assert abs(r["cosine"]) <= 1 + 1e-8 and abs(r["action_cosine"]) <= 1 + 1e-8


def score(r, stage, arm, m):
    # The publication's guard, TT-SVD accounting, geometry, time budgets, trace
    # monotonicity, hard ceiling and stored/exterior ranks all apply unchanged.
    q = prior_score(r, "ranked" if arm == "ranked" else "joint", m)
    q.update(arm=arm, stage=stage, eligible=eligible(r), input=r["digest"], output=m["output"])
    if "pre" in q:
        q.update(
            excess=q["pre"] - q["selected_opt"],
            scratch=m["bill"]["estimated_peak"],
            numerical_excess=q["numerical"] - q["selected_opt"],
        )
        if stage == "fixed":
            assert (q["width"], q["chosen_r"], q["attempts"]) == (6, 6, 1)
            s = r["fixed"]["gauge"]["adaptive" if arm in ("adaptive", "drift") else "joint"]
            for k in ("target", "outside", "inside", "cosine", "action_cosine", "missed", "span"):
                q[k] = s[k]
            q["complement"] = r["fixed"]["gauge"]["exterior"]
            if arm in ("predict", "joint"):
                q.update(r["fixed"]["gauge"]["response"])
    elif arm == "ranked":
        q["scratch"] = m.get("scratch_bytes")
    return q


def cold(calls):
    # Compare the actual cold actions, including numerical-input errors. These
    # are independent executions, and none of their elapsed time is reused.
    for a, b in (("adaptive", "drift"), ("predict", "joint")):
        x, y = calls[a], calls[b]
        if "pre" not in x or "pre" not in y:
            continue
        for k in ("left", "width", "chosen_r", "r", "off"):
            assert x[k] == y[k]
        for k in ("pre", "numerical", "training"):
            near(x[k], y[k], 1e-8)
        near(x["post"], y["post"], x["displacement"] + y["displacement"] + 1e-8)


def check(r, i, job, digest, source, parent, identity):
    check_case(r, i, job, digest, source, parent)
    ans = []
    for stage in ("fixed", "auto"):
        if stage not in r:
            continue
        block = r[stage]
        assert block["stage"] == stage and block["i"] == i and block["source"] == identity
        assert block["digest"] == r["digest"]
        assert 0 < block["rss"] < 2048 and block["observer"] > 0 and block["prep"] > 0
        calls = dict(block["calls"])
        if stage == "fixed":
            assert set(calls) == set(campaign.FACTORIAL)
            observer(block["gauge"], r["windows"], calls)
        else:
            assert set(calls) == (
                set(campaign.FACTORIAL[1:]) if campaign.ablate(r["row"]) else {"joint"}
            )
            assert block["gauge"] is None
            calls.update(r["calls"])
        if campaign.ablate(r["row"]):
            cold(calls)
        ans.extend(score(r, stage, k, calls[k]) for k in sorted(calls))
    return ans


def load():
    with gzip.open(CALLS, "rt") as f:
        return [json.loads(s) for s in f]


def gather(folder):
    rows = []
    for i, (r, seed) in enumerate(campaign.inventory()):
        b = old.read(folder / "base" / f"{i}.json.gz")
        for stage in ("fixed", "auto") if campaign.ablate(r) else ("auto",):
            b[stage] = old.read(folder / stage / f"{i}.json.gz")
        rows.append(b)
    return rows


def audit(pack=None):
    from .analysis import summarize

    assert __debug__
    jobs = list(campaign.inventory())
    prevrows = dict(baseline.submitted())
    assert len(prevrows) == 830 and list(prevrows) == jobs[:830]
    assert len(set(jobs)) == len(jobs) == 902
    source = old.sha(Path(baseline.__file__).read_bytes())
    parent = prev.source()
    identity = campaign.source()
    rows = gather(pack) if pack else load()
    assert len(rows) == len(jobs)
    failed_preparations = json.loads((HERE / "exports.json").read_text())
    assert [(a["extra_args"], a["shard"]) for a in failed_preparations] == [
        (n, s) for n in (0, 1) for s in (0, 1)
    ]
    for a in failed_preparations:
        assert (
            a["shard"] == a["i"] and a["expected"] == rows[a["i"]]["digest"] != a["reconstructed"]
        )
        assert a["status"] == "preparation rejected before solver"
    scores = []
    for i, (r, task) in enumerate(zip(rows, jobs)):
        try:
            scores.extend(check(r, i, task, prevrows.get(task), source, parent, identity))
        except Exception as ex:
            raise ValueError((i, task)) from ex
    assert len(scores) == 902 * 3 + 84 * 6
    report = summarize(rows, scores)
    stream = io.StringIO()
    table = csv.DictWriter(stream, fieldnames=sorted(set().union(*(s.keys() for s in scores))))
    table.writeheader()
    table.writerows(scores)
    with gzip.open(prev.HERE / "calls.jsonl.gz", "rt") as stream0:
        archived = [json.loads(line)["methods"]["joint"] for line in stream0]
    assert len(archived) == 830
    report["replication"] = {
        k: max(abs(r["calls"]["adaptive"][k] - p[k]) for r, p in zip(rows, archived))
        for k in ("pre", "post")
    }
    output = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if pack:
        (HERE / "scores.csv.gz").write_bytes(packed(stream.getvalue()))
        (HERE / "summary.json").write_text(output)
        CALLS.write_bytes(
            packed(
                "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows)
            )
        )
    else:
        assert gzip.decompress((HERE / "scores.csv.gz").read_bytes()).decode() == stream.getvalue()
        assert (HERE / "summary.json").read_text() == output
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path)
    r = audit(p.parse_args().pack)
    print("Isolated", r["calls"], r["criteria"])
