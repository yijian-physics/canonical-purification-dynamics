"""Aggregate fixed-partition and selected-window results; no solver calls."""

from collections import Counter, defaultdict
from statistics import median


def success(m):
    return m["status"] == "pass"


def tallies(records):
    out = dict(n=len(records))
    out.update(Counter(r["reason"] for r in records))
    out.setdefault("pass", 0)
    out["cost_s"] = sum(m["seconds"] for m in records)
    out["median_s"] = median(m["seconds"] for m in records)
    out["rss"] = max(m["rss"] for m in records)
    if records[0]["arm"] == "ranked":
        out["backends"] = Counter(r["backend"] for r in records)
        out["backend_passes"] = Counter(r["backend"] for r in records if success(r))
        return out
    ready = [m for m in records if "pre" in m]
    if not ready:
        return out
    out.update(
        feasible=sum(m["selected_opt"] + m["margin"] < 0.01 for m in ready),
        precut=sum(m["pre"] + m["margin"] < 0.01 for m in ready),
        numerical=sum(m["numerical"] + m["margin"] < 0.01 for m in ready),
        postcut=sum(m["post"] + m["margin"] < 0.01 for m in ready),
        pass_output=sum(success(m) and m["output_cap"] for m in ready),
        pass_both=sum(success(m) and m["both_cap"] for m in ready),
        pass_strict32=sum(success(m) and max(m["stored"], m["bond"]) <= 32 for m in ready),
        peak_input=max(m["bond"] for m in ready),
        peak_output=max(m["stored"] for m in ready),
        peak_split=max(m["split"] for m in ready),
        peak_stored=max(m["maximum"] for m in ready),
        peak_exterior=max(m["inherited"] for m in ready),
        exterior_gt32=sum(m["inherited"] > 32 for m in ready),
        peak_work=max(m["work"] for m in ready),
        max_defect=max(m["defect"] for m in ready),
        selected=Counter(f"{m['width']}/{m['chosen_r']}" for m in ready),
        union=Counter(str(m["union"]) for m in ready),
        split_gt32=sum(m["split"] > 32 for m in ready),
        retries=sum(m["attempts"] > 1 for m in ready),
        median_split=median(m["split"] for m in ready),
        max_displacement=max(m["displacement"] for m in ready),
        attempts=sum(m["attempts"] for m in ready),
        queries=sum(m["queries"] for m in ready),
        refused=sum(m["refused"] for m in ready),
        rejected_s=sum(m["rejected"] for m in ready),
    )
    return out


def pairs(by_id, ids, old, new):
    gains = [i for i in ids if success(by_id[i][new]) and not success(by_id[i][old])]
    losses = [i for i in ids if success(by_id[i][old]) and not success(by_id[i][new])]
    active = lambda m: m["motion"] >= 0.02 and m["overlap"] > 0.0001
    return dict(
        gains=len(gains),
        losses=len(losses),
        net=len(gains) - len(losses),
        active_rescues=sum(active(by_id[i][new]) for i in gains),
    )


def auc(x, y):
    pos = [v for v, label in zip(x, y) if label]
    neg = [v for v, label in zip(x, y) if not label]
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def diagnostics(rows, by_id, ids):
    triggers = []
    for i in ids:
        q = by_id[i]
        cur, wide, trig = (q[a] for a in ("current", "68", "trigger"))
        calls = rows[i]["methods"]["trigger"]["trials"]
        near_trigger = calls[0]["residual"] >= 0.01
        assert near_trigger == (len(calls) > 1)
        triggers.append((near_trigger, success(cur), success(wide), success(trig)))
    oracle = sum(w or c for _, c, w, t in triggers)
    info = dict(
        wider=sum(u for u, c, w, t in triggers),
        oracle=oracle,
        helpful=sum(u and not c and t for u, c, w, t in triggers),
        missed=sum(not u and not c and w for u, c, w, t in triggers),
        unnecessary=sum(u and c for u, c, w, t in triggers),
        harmful=sum(u and c and not t for u, c, w, t in triggers),
    )
    # Relate comparable estimates on the same support to guarded action failure.
    # Use the 4/6 rank-only action for its separated marginal diagnostics.
    for arm in ("rank", "66"):
        logs = [rows[i]["methods"][arm]["trials"][0] for i in ids]
        y = [by_id[i][arm]["pre"] + by_id[i][arm]["margin"] >= 0.01 for i in ids]
        info[arm] = dict(
            pre_fails=sum(y),
            auc={
                k: auc([r[k] for r in logs], y)
                for k in ("residual", "gap", "leak", "physical", "reference", "deficit")
            },
        )
    buckets = defaultdict(list)
    for i in ids:
        trials = rows[i]["methods"]["joint"]["trials"]
        for a, b in zip(trials, trials[1:]):
            if "action_change" not in b:
                continue
            label = f"{a['w']}{a['r']}"
            action = f"{label} to {b['w']}{b['r']}"
            prior = by_id[i]["rank" if label == "46" else label]
            fail = prior["pre"] + prior["margin"] >= 0.01
            buckets[action].append((b["action_change"], fail))
    info["action"] = {
        k: dict(n=len(v), pre_fails=sum(t for a, t in v), auc=auc(*zip(*v)))
        for k, v in buckets.items()
    }
    return info


def summarize(rows, scores):
    by_id = defaultdict(dict)
    for s in scores:
        by_id[s["i"]][s["arm"]] = s
    subsets = defaultdict(list)
    for i, q in by_id.items():
        c = q["current"]
        # At N=7 both fixed policies fit 6/6. Preserve the single charged call.
        if c["n"] == 7 and "66" in q:
            q["68"] = q["66"]
        if c["kind"] == "main":
            subsets[c["bin"] + "_main"].append(i)
            subsets[f"main_{c['n']}"].append(i)
            if c["n"] > 5:
                subsets["large"].append(i)
        elif c["kind"] == "held":
            subsets["rotation1" if i < 722 else "rotation2"].append(i)
        elif c["kind"] == "fresh":
            if c["motion"] >= 0.02 and c["overlap"] > 0.0001:
                subsets["overlapping"].append(i)
            subsets["fresh_rotation" if c["seed"] else "fresh_direct"].append(i)
            subsets[f"fresh_{c['n']}"].append(i)
        subsets[c["kind"]].append(i)
    groups = {}
    paired = {}
    for key, ids in subsets.items():
        shared = set.intersection(*(set(by_id[i]) for i in ids))
        groups[key] = {arm: tallies([by_id[i][arm] for i in ids]) for arm in shared}
        paired[key] = {
            f"{a}_to_{b}": pairs(by_id, ids, a, b)
            for a, b in (
                ("current", "joint"),
                ("current", "rank"),
                ("rank", "joint"),
                ("width", "joint"),
                ("68", "wide"),
                ("68", "width"),
                ("44", "current"),
                ("66", "68"),
                ("wide", "joint"),
                ("trigger", "joint"),
                ("ranked", "joint"),
            )
            if a in shared and b in shared
        }
    assert groups["main"]["current"]["pass"] == 251 and groups["low_main"]["current"]["pass"] == 68
    assert len(subsets["large"]) == 384 and len(subsets["fresh"]) == 72
    large = subsets["large"]
    for i in large + subsets["fresh"]:
        q = by_id[i]
        assert (
            q["joint"]["width"] == q["width"]["width"]
            and q["joint"]["chosen_r"] == q["width"]["chosen_r"]
        )
        assert abs(q["joint"]["pre"] - q["width"]["pre"]) < 1e-8
    p = paired["main"]["current_to_joint"]
    f = paired["fresh"]["current_to_joint"]
    criteria = dict(
        primary=p["net"] >= 60,
        regressions=p["losses"] <= 0.05 * 576,
        low=groups["low_main"]["joint"]["pass"] == 68,
        transfer=f["net"] >= 6,
        active=f["active_rescues"] >= 6,
        width=paired["large"]["rank_to_joint"]["net"] > 0,
        rank=paired["large"]["width_to_joint"]["net"] > 0,
    )
    criteria["passed"] = all(criteria.values())
    split = [i for i in large if by_id[i]["68"]["reason"] == "split"]
    tails = {
        str(k): sum(max(c["tails"][j] for c in rows[i]["spectra"]["target"]) >= 0.01 for i in split)
        for j, k in enumerate((32, 48, 64, 80, 128))
    }
    fresh_rows = [rows[i] for i in subsets["fresh"]]
    fresh = {}
    for source in ["input", "target"]:
        for feature in ("min01", "entropy"):
            val = [max(cut[feature] for cut in r["spectra"][source]) for r in fresh_rows]
            fresh[f"{source}_{feature}"] = [min(val), median(val), max(val)]
    for feature in ("overlap", "motion"):
        val = [r["inputs"][feature] for r in fresh_rows]
        fresh[feature] = [min(val), median(val), max(val)]
    return dict(
        groups=groups,
        paired=paired,
        criteria=criteria,
        diagnostics=diagnostics(rows, by_id, large),
        tails=tails,
        main_split_vs_wide=Counter(
            "less"
            if by_id[i]["joint"]["split"] < by_id[i]["wide"]["split"]
            else "more"
            if by_id[i]["joint"]["split"] > by_id[i]["wide"]["split"]
            else "same"
            for i in large
        ),
        svd_retries=sum(
            a.get("svd_retry", False)
            for r in rows
            for m in r["methods"].values()
            for a in m.get("trials", [])
        )
        + sum(
            c.get("retry", False)
            for r in rows
            for m in r["methods"].values()
            for c in m.get("cuts", [])
        ),
        fresh=fresh,
        observation_s=sum(r["observer"] + r["new_observer"] for r in rows),
        prep_s=sum(r["prep"] + r["new_prep"] for r in rows),
        profile_s=sum(r["profile"]["seconds"] for r in rows),
        initial_profile_s=sum(r.get("profile_initial", {}).get("seconds", 0.0) for r in rows),
        initial_profile_mismatch=sum(
            r["profile_initial"]["digest"] != r["digest"] for r in rows if "profile_initial" in r
        ),
        initial_shape_mismatch=sum(
            r["profile_initial"]["before"] != r["profile"]["before"]
            for r in rows
            if "profile_initial" in r
        ),
        max_rss=max(max(r["rss"], r["new_rss"], r["profile"]["rss"]) for r in rows),
    )
