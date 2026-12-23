"""Derive exposure-level diagnostics, paired timing ranges and a depth figure from audited runs."""

from collections import Counter, defaultdict
import csv, gzip, json, statistics
import matplotlib.pyplot as plt
import numpy as np

from .audit import arm, contact, records, release, trials, max_schmidt_delta
from .baseline import HERE
from .audit import outer_panel


def passed(r):
    return r["decision"] == "pass"


def cause(s, r):
    if r["decision"] != "loss":
        return r["decision"]
    if r["arm"] == "ranked":
        return "projected"
    if r["actual"]["optimum"] - s["margin"] >= 0.01:
        return "support"
    if r["numerical_pre"] + s["margin"] < 0.01:
        return "compression"
    return "fit"


def diagnostics(key, s, r, base):
    label = r["arm"]
    hit = passed(r)
    cap = 128 if label in ("joint", "rank", "wide") else 32 if label != "ranked" else None
    record = dict(zip(("group", "case", "mode", "seed", "depth"), key))
    record.update(
        n=s["n"],
        arm=label,
        backend=r["backend"],
        status=r["status"],
        decision=r["decision"],
        reason=cause(s, r),
        total_attempted_s=r["cost"],
        observer_s=r["observer"],
        prep_s=s["prep"],
        rss_mib=r["rss_mib"],
        incoming=s["bond"],
        output=r["retained"],
        motion=s["motion"],
        W=s["W"],
        fixed_loss=s["loss"],
        fixed_optimum=s["optimum"],
        loss4=s["support4"]["loss"],
        schmidt_delta=max_schmidt_delta(base, s),
        checkpoint_count=len(r["steps"]) - 1,
        last_time=r["steps"][-1][0],
        post=r["steps"][-1][1],
        guarded_peak=r["upper"],
        strict_input_output_pass=(hit and max(s["bond"], r["retained"]) <= cap) if cap else None,
    )
    if label == "ranked":
        return record
    options = trials(r) if label != "46" else []
    meta = r.get("entry", {})
    read = meta.get("queries", [])
    hit_queries = contact(s, read)
    mode = s["mode"] == "preserve"
    record.update(
        queries=len(read),
        touch=hit_queries,
        proposal_touch=contact(s, options or read),
        preserved=bool(mode and read and not hit_queries),
        fit_drift=r.get("fit_drift"),
        proposals=len(options) if options else 1,
        refused=sum(t["reason"] == "workspace" for t in options),
        discarded_proposal_s=sum(t["seconds"] for t in options if not t["selected"]),
    )
    if not meta:
        return record
    w, l = r["w"], r["left"]
    exterior = max(
        [1] + [len(x) for k, x in enumerate(s["schmidt"]["input"], 1) if not l < k < l + w]
    )
    assert r["retained"] == max(exterior, r["split_rank"])
    record.update(
        selected_w=w,
        selected_r=r["r"],
        union_r=r["query_r"],
        actual_loss=r["actual"]["loss"],
        actual_optimum=r["actual"]["optimum"],
        training=r["residual"],
        true_pre=r["true_pre"],
        numerical_pre=r["numerical_pre"],
        compression=meta["displacement"],
        inherited_exterior=exterior,
        cap=cap,
        split_rank=r["split_rank"],
        temporary_rank=r["bill"]["work_bond"],
        strict_output_pass=bool(hit and r["retained"] <= cap),
        raised_cuts=r["bill"].get("rank_raises", 0),
        escalated=any(t["w"] == 6 for t in options) and options[0]["w"] == 4 if options else False,
        unitary_defect=r["bill"]["max_unitary_defect"],
    )
    return record


def save_csv(data):
    fields = list(dict.fromkeys(k for r in data for k in r))
    with gzip.open(HERE / "diagnostics.csv.gz", "wt", newline="") as out:
        w = csv.DictWriter(out, fieldnames=fields)
        w.writeheader()
        w.writerows(data)


def bucket(rows):
    data = defaultdict(list)
    for r in rows:
        data[r["arm"]].append(r)
    out = {}
    for label, v in data.items():
        summary = dict(
            n=len(v),
            outcome=Counter(r["reason"] for r in v),
            backend=Counter(r["backend"] for r in v),
            solver_s=sum(r["total_attempted_s"] for r in v),
            median_s=statistics.median(r["total_attempted_s"] for r in v),
            observer_s=sum(r["observer_s"] for r in v),
            rss_mib=max(r["rss_mib"] for r in v),
            max_input=max(r["incoming"] for r in v),
            max_output=max(r["output"] for r in v),
        )
        if label != "ranked":
            selected = [r for r in v if "selected_w" in r]
            summary.update(
                selected=Counter(f"{r['selected_w']}/{r['selected_r']}" for r in selected),
                max_exterior=max((r["inherited_exterior"] for r in selected), default=0),
                max_new=max((r["split_rank"] for r in selected), default=0),
                max_tmp=max((r["temporary_rank"] for r in selected), default=0),
                max_displacement=max((r["compression"] for r in selected), default=0),
                strict_input_output=sum(r["strict_input_output_pass"] for r in v),
                strict_output=sum(r["strict_output_pass"] for r in selected),
                contacts_on_preserve=sum(r["touch"] for r in v if r["mode"] == "preserve"),
                raised_cuts=sum(r["raised_cuts"] for r in selected),
                refused=sum(r["refused"] for r in v),
                rejected_s=sum(r["discarded_proposal_s"] for r in v),
                escalated=sum(r["escalated"] for r in selected),
            )
        out[label] = summary
    return out


def limits(v):
    return (min(v), statistics.median(v), max(v)) if v else None


def pairs(timing):
    times = defaultdict(dict)
    for s in timing:
        (r,) = s["arms"]
        times[s["case"], s["seed"], s["d"]][r["arm"]] = r
    out = {}
    for case, d in sorted({(c, d) for c, i, d in times}):
        sets = [k for (c, i, depth), k in times.items() if (case, d) == (c, depth)]
        key = f"{case}/{d}"
        summary = dict(joint_pass=sum(passed(q["joint"]) for q in sets))
        for other in ("46", "wide", "ranked"):
            matched = [q for q in sets if passed(q[other]) and passed(q["joint"])]
            summary[other] = dict(
                other_pass=sum(passed(q[other]) for q in sets),
                matched=len(matched),
                other_s=limits([q[other]["cost"] for q in matched]),
                joint_s=limits([q["joint"]["cost"] for q in matched]),
                ratio=limits([q["joint"]["cost"] / q[other]["cost"] for q in matched]),
            )
        out[key] = summary
    return out


def plot(records):
    cases = [
        ("primary", "early", "change", "7 sites   ·   interacting, early time"),
        ("primary", "extended", "preserve", "11 sites   ·   padded exterior"),
        ("primary", "bridge_low", "change", "16 sites   ·   low-loss bridge"),
        ("new", "matched", "change", "9 sites   ·   fresh interacting"),
    ]
    labels = {"46": "Current", "joint": "Joint", "ranked": "Ranked S-II-P"}
    colors = ["#2360ae", "#dd6629", "#107a6b"]
    depths = [0, 1, 2, 4, 8, 16]
    fig, grid = plt.subplots(2, 2, figsize=(9.5, 6.5))
    for ax, (group, name, mode, title) in zip(grid.flat, cases):
        series = defaultdict(list)
        for (g, c, m, _, d), s in records.items():
            if (g, c, m) == (group, name, mode) and all(passed(arm(s, k)) for k in labels):
                series[d].append(s)
        for i, (k, col, marker) in enumerate(zip(labels, colors, "os^")):
            stats = []
            for d in depths:
                values = [1000 * arm(s, k)["cost"] for s in series[d]]
                stats.append(limits(values) or [np.nan] * 3)
            lo, mid, hi = np.array(stats).T
            ax.errorbar(
                np.arange(6) + (i - 1) * 0.08,
                mid,
                [mid - lo, hi - mid],
                color=col,
                marker=marker,
                markersize=5,
                capsize=2,
                linewidth=1.6,
                label=labels[k],
                elinewidth=0.9,
            )
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.22)
        ax.set_xticks(np.arange(6), [f"{d}\n({len(series[d])})" for d in depths])
        ax.set_xlim(-0.4, 5.4)
        ax.set_title(title, loc="left", fontsize=11, fontweight="medium")
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_ylabel("Solver time  (ms)")
        ax.tick_params(axis="both", labelsize=9)
    grid[0, 0].legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.04, 1.18), frameon=False)
    fig.suptitle(
        "Test B    /    Time at matched 1% accuracy", x=0.07, y=0.985, ha="left", fontweight="bold"
    )
    fig.subplots_adjust(wspace=0.32, hspace=0.56, left=0.10, right=0.98, bottom=0.15, top=0.80)
    fig.text(
        0.5,
        0.035,
        "Scrambling depth  (matched seeds)      •      Medians and full ranges on shared passes",
        ha="center",
    )
    fig.savefig(HERE / "depth.png", dpi=165)
    plt.close(fig)


def summary(states, timing):
    rows = []
    for key, s in states.items():
        base = states[key[:-1] + (0,)]
        rows.extend(diagnostics(key, s, r, base) for r in s["arms"])
    chosen = {k for k, s in states.items() if len(s["arms"]) > 3}
    controls = [
        r for r in rows if tuple(r[k] for k in ("group", "case", "mode", "seed", "depth")) in chosen
    ]
    primary = [r for r in rows if r["group"] == "primary"]

    def by_group(rows, keys):
        grouped = defaultdict(list)
        for r in rows:
            grouped["/".join(r[k] for k in keys)].append(r)
        return {k: bucket(v) for k, v in grouped.items()}

    summary = dict(
        release=release(states),
        primary=bucket(primary),
        controls=bucket(controls),
        inventories=by_group(rows, ["group"]),
        families=by_group(rows, ["group", "case", "mode"]),
        timings=pairs(timing),
    )
    pad = outer_panel()
    padded = [diagnostics(k, s, r, pad[k[:-1] + (0,)]) for k, s in pad.items() for r in s["arms"]]
    summary["pad"] = bucket(padded)
    save_csv(rows + padded)
    (HERE / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n"
    )
    return summary


def main():
    states, timing = records()
    out = summary(states, timing)
    print(out["release"])
    plot(states)


if __name__ == "__main__":
    main()
