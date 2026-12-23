"""Aggregate first attempts by fixed physical inventory. No production imports."""

from collections import Counter, defaultdict
from statistics import median


def ok(x):
    return x["status"] == "pass"


def span(v):
    a = list(v)
    return [min(a), median(a), max(a)] if a else None


def inventory(r, eligible):
    n, _, _, _, tag = r["row"]
    yield tag
    if tag == "main":
        yield f"main_{n}"
        loss = r["windows"]["4"]["L"]
        yield "low_main" if loss <= 1e-4 else "high_main" if loss >= 0.1 else "middle_main"
    if tag == "held":
        yield "rotation1" if r["i"] < 722 else "rotation2"
    if tag == "holdout":
        yield "rotated" if r["seed"] else "direct"
        if eligible:
            yield "eligible"
            yield "eligible_rotated" if r["seed"] else "eligible_direct"


def tally(group):
    counts = Counter(r["reason"] for r in group)
    counts.setdefault("pass", 0)
    out = dict(
        n=len(group),
        **counts,
        total_s=sum(r["seconds"] for r in group),
        median_s=median(r["seconds"] for r in group),
        rss=max(r["rss"] for r in group),
        strict_both=sum(ok(r) and max(r["bond"], r["stored"]) <= 128 for r in group),
    )
    if group[0]["arm"] == "ranked":
        out["backend"] = Counter(r["backend"] for r in group)
        out["passed_backend"] = Counter(r["backend"] for r in group if ok(r))
        return out
    y = [s for s in group if "pre" in s]
    out["feasible"] = sum(s["selected_opt"] + s["margin"] < 0.01 for s in y)
    out["pre_ok"] = sum(s["pre"] + s["margin"] < 0.01 for s in y)
    out["post_ok"] = sum(s["post"] + s["margin"] < 0.01 for s in y)
    out["selected"] = Counter(f"{s['width']}/{s['chosen_r']}" for s in y)
    out["refused"] = sum(s["refused"] for s in y)
    out["attempts"] = sum(s["attempts"] for s in y)
    out["rejected_s"] = sum(s["rejected"] for s in y)
    for k in (
        "pre",
        "numerical",
        "post",
        "training",
        "target",
        "outside",
        "cosine",
        "action_cosine",
        "excess",
        "motion",
        "overlap",
        "displacement",
        "opt",
        "selected_opt",
        "defect",
        "scratch",
        "split",
        "work",
        "maximum",
        "inherited",
        "stored",
        "bond",
        "complement",
        "condition",
        "sylvester_condition",
        "near_null",
        "null_rhs",
        "regularized_shift",
        "threshold_shift",
        "support",
        "strict_support",
        "loss",
        "selected_loss",
    ):
        z = span(s[k] for s in y if k in s)
        if z is not None:
            out[k + "_range"] = z
    return out


def contrast(pairs):
    a = [(u, v) for u, v in pairs if "pre" in u and "pre" in v]
    complete = [
        (u, v)
        for u, v in a
        if u["status"] in ("pass", "loss", "uncertain")
        and v["status"] in ("pass", "loss", "uncertain")
    ]
    out = dict(
        gains=sum(not ok(u) and ok(v) for u, v in pairs),
        losses=sum(ok(u) and not ok(v) for u, v in pairs),
        total=len(pairs),
        both_on_time=len(complete),
        same_geometry=sum((u["width"], u["chosen_r"]) == (v["width"], v["chosen_r"]) for u, v in a),
    )
    out["net"] = out["gains"] - out["losses"]
    for k in ("pre", "post", "outside", "target", "training", "numerical"):
        valid = [(u[k], v[k]) for u, v in complete if k in u and k in v]
        if valid:
            out[k] = dict(
                n=len(valid),
                better=sum(y < x for x, y in valid),
                meaningful=sum(y < x - 1e-7 for x, y in valid),
                worse=sum(y > x + 1e-7 for x, y in valid),
                ratio=span(y / x for x, y in valid if x > 0),
                difference=span(y - x for x, y in valid),
            )
    return out


def criteria(report):
    main = report["groups"]["main"]
    p = report["paired"]["main"]
    f = report["paired"]["fixed_eligible"]
    a = report["paired"]["eligible"]
    good = f["both_on_time"] == a["both_on_time"] == f["total"] == a["total"] and f["total"] >= 24
    return dict(
        low=report["groups"]["low_main"]["joint"]["pass"] == 68,
        coverage=p["net"] >= -0.02 * 576,
        losses=p["losses"] <= 0.03 * 576,
        cost=main["joint"]["total_s"] <= 3 * main["adaptive"]["total_s"],
        eligible=good,
        fixed=good and f["pre"]["ratio"][1] <= 0.95 and 3 * f["pre"]["better"] >= 2 * f["total"],
        auto=good and a["pre"]["ratio"][1] < 1,
    )


def summarize(rows, scores):
    by = defaultdict(dict)
    groups = defaultdict(list)
    for x in scores:
        by[x["stage"], x["i"]][x["arm"]] = x
    for (stage, i), v in by.items():
        pfx = "fixed_" if stage == "fixed" else ""
        for key in inventory(rows[i], v["joint"]["eligible"]):
            groups[pfx + key].append(v)
    out = dict(groups={}, paired={}, calls=len(scores), cases=len(rows))
    for key, idx in groups.items():
        arms = set.intersection(*(set(x) for x in idx))
        out["groups"][key] = {a: tally([x[a] for x in idx]) for a in sorted(arms)}
        out["paired"][key] = contrast([(x["adaptive"], x["joint"]) for x in idx])
    # Diagnose the switch from large fitting halos to no halo separately
    # from action improvements on the same support.
    out["main_transitions"] = {}
    out["regressions"] = []
    for calls in groups["main"]:
        before, after = calls["adaptive"], calls["joint"]
        if "pre" not in before or "pre" not in after:
            continue
        key = f"{before['width']}/{before['chosen_r']} to {after['width']}/{after['chosen_r']}"
        counts = out["main_transitions"].setdefault(key, Counter())
        counts["n"] += 1
        for name, row in (("published", before), ("joint", after)):
            counts[name] += ok(row)
        counts["gain"] += int(ok(after) and not ok(before))
        counts["lost"] += int(ok(before) and not ok(after))
        if ok(before) and not ok(after):
            raw = rows[before["i"]]
            rec = dict(
                i=before["i"],
                geometry=key,
                reason=after["reason"],
                prior=before["peak"],
                joint=after["peak"],
            )
            for name, call in (
                ("adaptive", raw["calls"]["adaptive"]),
                ("joint", raw["auto"]["calls"]["joint"]),
            ):
                proposal = call["trials"][0]
                if proposal["reason"] != "workspace" and proposal["w"] == proposal["r"] == 6:
                    rec[name + "_trigger"] = max(
                        proposal["residual"], 8 * proposal["check"], 15 * proposal["deficit"]
                    )
            out["regressions"].append(rec)
    out["criteria"] = criteria(out)
    out["criteria"]["passed"] = all(out["criteria"].values())
    stages = rows + [r["auto"] for r in rows] + [r["fixed"] for r in rows if "fixed" in r]
    out["prep_s"] = sum(r["prep"] for r in stages)
    out["observer_s"] = sum(r["observer"] for r in stages)
    out["gauge_s"] = sum(r["fixed"]["gauge"]["seconds"] for r in rows if "fixed" in r)
    out["rss"] = max(r["rss"] for r in stages)
    out["cold"] = {}
    for stage in ("auto", "fixed"):
        compare = []
        for tag in ("holdout", "high"):
            for x in groups[("fixed_" if stage == "fixed" else "") + tag]:
                compare.extend([(x["adaptive"], x["drift"]), (x["predict"], x["joint"])])
        values = [(x, y) for x, y in compare if "pre" in x and "pre" in y]
        out["cold"][stage] = dict(
            pairs=len(compare),
            complete=len(values),
            max_pre=max(abs(u["pre"] - v["pre"]) for u, v in values),
            max_post=max(abs(u["post"] - v["post"]) for u, v in values),
            same_tensor=sum(u["output"] == v["output"] for u, v in values),
        )
    return out
