"""Rebuild signed grades, fixed and used geometries, contact labels and cluster summaries."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from statistics import median
import sys
from . import campaign, candidate
from ..cold import Context
from .campaign import HERE, JOBS, obs, old
from ...predictor_drift_lift.scramble import audit as prior, analysis as report
from ...adaptive_support_bond_lift.scramble.audit import arm, close, contact, cluster


def depths(group):
    if group == "swap":
        return (0, 1)
    if group in ("pad", "padfresh"):
        return (0, 16)
    return obs.DEPTHS


def check_detail(t):
    assert 0 <= t["delta"] < 1e-10 and 0 <= t["fresh_conversion"] < 1e-10
    if t["case"] in ("interacting", "matched", "far9"):
        assert set(t["detail"]) == {"input", "goal"}
        for quality in t["detail"].values():
            assert 0 <= quality["error"] + quality["tail"] < 1e-10
    else:
        assert t["detail"] is None and t["raw_hash"] == t["setup_digest"]


def verify_triggers(s, r):
    """Check each logged mass diagnostic, cost veto and direct width jump."""
    if "entry" not in r:
        return
    attempts = r["entry"]["trials"]
    queries = r["entry"]["queries"]
    for i, t in enumerate(attempts):
        if t["reason"] == "workspace":
            continue
        w, k = t["w"], t["r"]
        if k != w:
            continue
        q = next(a for a in queries if (a["w"], a["r"]) == (w, k))
        cols, rem = divmod(q["elements"], 4**w)
        assert not rem and cols >= 1
        close(abs(q["mass"] - 1), t["deficit"], 1e-10)
        following = attempts[i + 1] if i + 1 < len(attempts) else None
        if (w, k) == (6, 6) and s["n"] > 7:
            risk = (2 * t["deficit"]) ** 0.5
            close(risk, t["mass_risk"], 1e-12)
            fire = (
                max(t["residual"], 8 * t["check"], 15 * t["deficit"]) > 0.005
                or risk > 0.3 * Context.tolerance
            )
            assert t.get("halo_cost_limit", False) == (fire and cols > 64)
            if fire and cols <= 64:
                assert following and (following["w"], following["r"]) == (6, 8)
            else:
                assert following is None
        else:
            assert "mass_risk" not in t
        if t.get("direct_bytes"):
            assert w == 4 and s["n"] >= 7 and cols >= 128
            if t["direct_bytes"] <= 1024**3:
                assert following and (following["w"], following["r"]) == (6, 6)


def verify_stage(s, t, stage, source):
    assert t["source"] == source
    assert prior.key(s) == prior.key(t)
    for k in ("n", "j", "W", "R", "ops"):
        assert s[k] == t[k]
    assert len(t["target_digest"]) == len(t["raw_hash"]) == 64
    check_detail(t)
    if stage == "base":
        assert t["raw_hash"] == t["setup_digest"]
        for k in ("ci", "co", "loss", "optimum", "motion"):
            close(s[k], t[k], 2e-7)
    else:
        for k in ("setup_digest", "margin", "conversion"):
            assert s[k] == t[k]
    if t["detail"] is None:
        for k in ("setup_digest", "target_digest"):
            assert s[k] == t[k]
    assert tuple(r["arm"] for r in t["arms"]) == campaign.expected(stage, t["group"], t["seed"])
    record = t if stage == "base" else s | t
    for r in t["arms"]:
        prior.match(record, r)
        if stage == "sweep":
            verify_triggers(record, r)
        assert len(r["final_digest"]) == 64
        if r["arm"] == "joint" and r["status"] == "complete":
            ancestor = arm(s, "joint")
            if ancestor["status"] == "complete":
                for k in ("numerical_pre", "true_pre", "residual"):
                    close(r[k], ancestor[k], 2e-7)
                close(r["steps"][-1][1], ancestor["steps"][-1][1], 2e-7)


def records(path=HERE, baseline=False):
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled.")
    for line in (HERE.parent / "cold.sha256").read_text().splitlines():
        digest, file = line.split()
        assert sha256((HERE.parents[2] / file).read_bytes()).hexdigest() == digest
    archived = prior.records()
    base = iter(old.read(path / "base.jsonl.gz"))
    before = campaign.identity("base")
    if not baseline:
        after = candidate.identity("sweep")
        new = iter(old.read(path / "sweep.jsonl.gz"))
    result = {}
    assert len(JOBS) == len(set(JOBS)) == 108
    for job in JOBS:
        seq = []
        for d in depths(job[0]):
            key = (*job, d)
            x = archived[key]
            s = next(base)
            verify_stage(x, s, "base", before)
            if not baseline:
                t = next(new)
                verify_stage(s, t, "sweep", after)
                s["arms"].extend(t["arms"])
                s["paired_target"] = s["target_digest"] == t["target_digest"]
                s["reexport"] = t["raw_hash"] != t["setup_digest"]
                s["drift"] = t["delta"]
                s["paired_detail"] = t["detail"]
                s["paired_prep"] = t["prep"]
            s["archived_input"] = x["setup_digest"] == s["setup_digest"]
            s["archived_target"] = x["target_digest"] == s["target_digest"]
            s["goal_agrees"] = s.get("paired_target", True)
            for label in ["adaptive", "joint", "ranked"]:
                a = arm(x, label)
                s["old_" + label] = dict(
                    decision=a["decision"],
                    cost=a["cost"],
                    upper=a["upper"],
                    true_pre=a.get("true_pre"),
                )
            result[key] = s
            seq.append(s)
        cluster([dict(q, group="pad") for q in seq] if job[0] == "padfresh" else seq)
    assert next(base, None) is None
    if not baseline:
        assert next(new, None) is None
    assert Counter(s["group"] for s in result.values()) == dict(
        primary=240, repeat=36, swap=4, new=162, pad=6, fresh=162, padfresh=6
    )
    for (g, name, m, seed, d), s in result.items():
        if name in ("far7", "far9"):
            orig = {"pad": "new", "padfresh": "fresh"}.get(g, g)
            case = (
                "extended"
                if name == "far7"
                else "matched"
                if g in ("pad", "padfresh")
                else "interacting"
            )
            src = result[orig, case, "preserve", seed, 0]
            for k in ("ci", "co", "loss", "motion", "optimum"):
                close(s[k], src[k], 2e-7)
            for r in s["arms"]:
                assert "entry" not in r or not contact(s, r["entry"]["queries"])
    return result


def release(states):
    main = [s for s in states.values() if s["group"] == "primary"]
    cols = ("joint", "sweep", "ranked")
    scores = [[arm(s, k)["decision"] == "pass" for k in cols] for s in main]
    before, after, ranked = map(sum, zip(*scores))
    gains = sum(not a and b for a, b, _ in scores)
    lost = sum(a and not b for a, b, _ in scores)
    assert gains - lost == after - before
    seconds = {k: sum(arm(s, k)["cost"] for s in main) for k in cols}
    return dict(
        n=len(main),
        joint=before,
        sweep=after,
        ranked=ranked,
        gains=gains,
        regressions=lost,
        seconds=seconds,
        cost_ratio=seconds["sweep"] / seconds["joint"],
    )


def comparison(states):
    def one(group):
        table = report.original.bucket(group)
        for k in ("joint", "sweep"):
            sub = [r for r in group if r["arm"] == k and "true_pre" in r]
            if sub:
                table[k]["median_pre"] = median(r["true_pre"] for r in sub)
                table[k]["median_train"] = median(r["training"] for r in sub)
                table[k]["contact_max_disjoint"] = max(
                    (r["fit_drift"] for r in sub if not r["touch"]), default=0.0
                )
                table[k]["peak_bytes"] = max(r["estimated_peak"] for r in sub)
        keys = {tuple(r[k] for k in ("group", "case", "mode", "seed", "depth")) for r in group}
        paired = [(arm(states[key], "joint"), arm(states[key], "sweep")) for key in sorted(keys)]
        table["paired"] = dict(
            gains=sum(a["decision"] != "pass" and b["decision"] == "pass" for a, b in paired),
            losses=sum(a["decision"] == "pass" and b["decision"] != "pass" for a, b in paired),
            joint_accuracy_alone=sum(
                a["upper"] < 0.01 and a["status"] == "complete" for a, b in paired
            ),
            sweep_accuracy_alone=sum(
                b["upper"] < 0.01 and b["status"] == "complete" for a, b in paired
            ),
        )
        table["archived"] = {
            a: sum(states[key]["old_" + a]["decision"] == "pass" for key in keys)
            for a in ("adaptive", "joint", "ranked")
        }
        return table

    data = []
    for key, s in states.items():
        for r in s["arms"]:
            row = report.diagnostics(key, s, r, states[key[:-1] + (0,)])
            if r["arm"] == "sweep":
                row["prep_s"] = s["paired_prep"]
            row["prior_input_matches"] = s["archived_input"]
            row["prior_target_matches"] = s["archived_target"]
            for name in ("adaptive", "joint", "ranked"):
                row["archived_" + name] = s["old_" + name]["decision"]
            if r["arm"] == "sweep":
                trials = r.get("entry", {}).get("trials", [])
                row.update(
                    mass_risk=next((q["mass_risk"] for q in trials if "mass_risk" in q), None),
                    cost_veto=any(q.get("halo_cost_limit", False) for q in trials),
                    direct_width=any(0 < q.get("direct_bytes", 0) <= 1024**3 for q in trials),
                    first_window="/".join(map(str, (trials[0]["w"], trials[0]["r"])))
                    if trials
                    else None,
                )
            data.append(row)

    def collect(rows, *keys):
        return {"/".join(k): one(group) for k, group in report.groupby(rows, *keys).items()}

    payload = dict(
        release=release(states),
        calls=len(data),
        cases=len(states),
        clusters=len(JOBS),
        cohorts=collect(data, "group"),
        families=collect(data, "group", "case", "mode"),
        fixed_bins=collect([r for r in data if r["group"] == "primary"], "fixed_bin"),
        max_geometry_drift=max(s["geometry_drift"] for s in states.values()),
        max_spectra_drift=max(s["spectra_error"] for s in states.values()),
        max_motion_drift=max(s["motion_drift"] for s in states.values()),
        max_memory_mib=max(r["rss_mib"] for r in data),
        old_input_differences=sum(not s["archived_input"] for s in states.values()),
        old_target_differences=sum(not s["archived_target"] for s in states.values()),
        matched_input_reloads=sum(s["reexport"] for s in states.values()),
        matched_input_distance=max(s["drift"] for s in states.values()),
        matched_target_differences=sum(not s["paired_target"] for s in states.values()),
        max_conversion=max(
            q["error"] + q["tail"]
            for s in states.values()
            if s["detail"]
            for k in ("detail", "paired_detail")
            for q in s[k].values()
        ),
        max_prior_precut_delta=max(
            abs(s["old_joint"]["true_pre"] - arm(s, "joint")["true_pre"])
            for s in states.values()
            if s["old_joint"]["true_pre"] is not None and "true_pre" in arm(s, "joint")
        ),
    )
    assert len(data) == 1472
    return payload, data


def audit(write=False):
    states = records()
    report_data, data = comparison(states)
    for name, txt in (
        ("summary.json", json.dumps(report_data, allow_nan=False, sort_keys=True, indent=1) + "\n"),
        ("diagnostics.csv.gz", report.csv_table(data)),
        ("clusters.csv", report.csv_table(list(report.cluster_rows(data)))),
    ):
        f = HERE / name
        if write:
            f.write_bytes(
                gzip.compress(txt.encode(), mtime=0) if name.endswith(".gz") else txt.encode()
            )
        else:
            assert (
                gzip.decompress(f.read_bytes()).decode() if name.endswith(".gz") else f.read_text()
            ) == txt
    print("Test B", report_data["cases"], report_data["calls"], report_data["release"])
    return report_data["release"]


if __name__ == "__main__":
    if "--base" in sys.argv:
        print("Matched baseline", len(records(baseline=True)))
    else:
        audit("--write" in sys.argv)
