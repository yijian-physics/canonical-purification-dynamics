"""Cluster summaries, failure inventory and fixed-loss depth curves."""

from collections import defaultdict, Counter
import numpy as np

from .audit import records, effective, max_schmidt_delta, classify
from .run import HERE
from .observer import DEPTHS
from ...adaptive_spatial_siip.crossing import save


def cluster_rows(results):
    by = defaultdict(list)
    failures = []
    for b in results.values():
        for r in b["arms"]:
            key = tuple(b[q] for q in ("group", "case", "mode", "seed")) + (r["arm"],)
            by[key].append((b, r))
            if r["decision"] != "pass":
                v = r.get("actual", {})
                failures.append(
                    dict(
                        group=b["group"],
                        case=b["case"],
                        mode=b["mode"],
                        seed=b["seed"],
                        d=b["d"],
                        arm=r["arm"],
                        reason=classify(b, r),
                        upper=r["upper"],
                        loss=b["loss"],
                        optimum=b["optimum"],
                        w=r.get("w"),
                        selected_loss=v.get("loss"),
                        selected_opt=v.get("optimum"),
                        true_pre=r.get("true_pre"),
                        displacement=r.get("entry", {}).get("displacement"),
                        cost=r["cost"],
                        status=r["status"],
                        last=r["steps"][-1][0],
                    )
                )
    rows = []
    for (group, name, mode, seed, arm), pairs in by.items():
        base = pairs[0][0]
        final = pairs[-1][0]
        passes = [r["decision"] == "pass" for _, r in pairs]
        row = dict(
            group=group,
            case=name,
            mode=mode,
            seed=seed,
            arm=arm,
            visits=len(pairs),
            passed=sum(passes),
            all_pass=all(passes),
            loss=base["loss"],
            optimum=base["optimum"],
            motion=base["motion"],
            peak=max(r["upper"] for _, r in pairs),
            cost_s=sum(r["cost"] for _, r in pairs),
            max_rss=max(r["rss_mib"] for _, r in pairs),
            max_drift=max(b["geometry_drift"] for b, _ in pairs),
            schmidt_change=max_schmidt_delta(base, final),
        )
        for key, (b, r) in zip(("first", "last"), (pairs[0], pairs[-1])):
            row.update(
                {
                    key + "_" + k: r.get(k)
                    for k in (
                        "upper",
                        "true_pre",
                        "numerical_pre",
                        "cost",
                        "total",
                        "span",
                        "training",
                        "outside",
                        "missing",
                        "inside",
                        "residual_outside",
                        "fit_drift",
                        "retained",
                        "backend",
                    )
                }
            )
            row[key + "_input_rank"] = effective(b, "input")
            row[key + "_goal_rank"] = effective(b, "goal")
        rows.append(row)
    return rows, failures


def scorecard(results):
    data = defaultdict(list)
    for b in results.values():
        arms = {r["arm"]: r for r in b["arms"]}
        for arm, r in arms.items():
            for name in (b["case"] + " " + b["mode"], "total"):
                data[b["group"], name, arm].append((b, r, arms["v2"]))
    for (group, name, arm), obs in data.items():

        def passed(r):
            return r["decision"] == "pass"

        def peak(r):
            if arm == "ranked":
                return max(r["work_rank"], r["velocity_bond"])
            return r["bill"]["work_bond"]

        yield dict(
            group=group,
            stratum=name,
            arm=arm,
            inputs=len(obs),
            passed=sum(passed(r) for b, r, v in obs),
            gains=sum(passed(r) and not passed(v) for b, r, v in obs),
            regressions=sum(not passed(r) and passed(v) for b, r, v in obs),
            stops=sum(r["decision"] == "budget" for b, r, v in obs),
            inherited_gt32=sum(r["retained"] > 32 and b["bond"] > 32 for b, r, v in obs),
            pass_output32=sum(passed(r) and r["retained"] <= 32 for b, r, v in obs),
            pass_both32=sum(passed(r) and max(r["retained"], b["bond"]) <= 32 for b, r, v in obs),
            max_retained=max(r["retained"] for b, r, v in obs),
            max_work=max(peak(r) for b, r, v in obs),
            max_rss=max(r["rss_mib"] for b, r, v in obs),
            median_cost=np.median([r["cost"] for b, r, v in obs]),
            median_total=np.median([r["total"] for b, r, v in obs]),
            max_cost=max(r["cost"] for b, r, v in obs),
        )


def diagnostics(results):
    """Retrospective alarms. No solver decisions depend on these comparisons."""
    for group in ("primary", "fresh", "swap"):
        for arm in ("v2", "single", "combined"):
            for name in ("residual", "check", "max"):
                counts = Counter()
                for b in results.values():
                    if b["group"] != group:
                        continue
                    (r,) = [r for r in b["arms"] if r["arm"] == arm]
                    if r["decision"] not in ("pass", "loss"):
                        counts["unclear"] += 1
                        continue
                    x, y = r["residual"], r["entry"]["check"]
                    alarm = {"residual": x, "check": y, "max": max(x, y)}[name] >= 0.01
                    match = r["decision"] == "loss"
                    counts[("t" if alarm == match else "f") + ("p" if alarm else "n")] += 1
                yield dict(
                    group=group,
                    arm=arm,
                    score=name,
                    threshold=0.01,
                    **{k: counts[k] for k in ("tp", "fp", "tn", "fn", "unclear")},
                )


def timing_table(repeats):
    pairs = defaultdict(dict)
    rows = []
    for b in repeats:
        (r,) = b["arms"]
        pairs[(b["case"], b["mode"], b["seed"], r["arm"])][b["d"]] = r
    for (name, mode, seed, arm), pair in pairs.items():
        a, b = pair[0], pair[16]
        ok = a["decision"] == b["decision"] == "pass"
        rows.append(
            dict(
                case=name,
                mode=mode,
                seed=seed,
                arm=arm,
                first=next(iter(pair)),
                backend=b["backend"],
                matched=ok,
                ratio=b["cost"] / a["cost"] if ok else None,
                **{
                    k + "_" + str(i): row[k]
                    for k in ("cost", "total", "rss_mib", "upper")
                    for i, row in pair.items()
                },
            )
        )
    return rows


def chart(results):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    layouts = [
        ("uncoupled", "change", "7 sites", "Zero loss · change"),
        ("extended", "preserve", "11 sites", "Padded · preserve"),
        ("bridge_low", "change", "16 sites", "Low bridge · change"),
        ("interacting", "change", "9 sites", "Interacting · change"),
    ]
    colors = {"v2": "#ae4c1c", "combined": "#006c7d", "ranked": "#4b4290"}
    labels = {"v2": "V2", "combined": "Combined", "ranked": "Ranked S-II-P"}
    fig, axes = plt.subplots(2, len(layouts), figsize=(12, 5.6), sharex=True, sharey="row")
    x = np.arange(len(DEPTHS))
    for i, (name, mode, ns, what) in enumerate(layouts):
        used = [
            b
            for b in results.values()
            if b["group"] == "fresh" and b["case"] == name and b["mode"] == mode
        ]
        for idx, arm in enumerate(colors):
            block = [
                [next(r for r in b["arms"] if r["arm"] == arm) for b in used if b["d"] == d]
                for d in DEPTHS
            ]
            for j, key in enumerate(("upper", "cost")):
                ax = axes[j, i]
                y = np.array(
                    [
                        [z[key] if j or z["decision"] != "budget" else np.nan for z in rows]
                        for rows in block
                    ]
                ) * (1000 if j else 100)
                # Missing endpoints are censored, never plotted as accurate points.
                xx = x + (idx - 1) * 0.065
                med = np.ma.median(np.ma.masked_invalid(y), axis=1)
                ax.plot(
                    xx,
                    med,
                    marker=("s", "o", "^")[idx],
                    ms=4,
                    lw=1.5,
                    label=labels[arm],
                    color=colors[arm],
                )
                ax.fill_between(
                    xx,
                    np.ma.masked_invalid(y).min(1),
                    np.ma.masked_invalid(y).max(1),
                    color=colors[arm],
                    alpha=0.12,
                    lw=0,
                )
                if j:
                    timeout = [
                        k
                        for k, rows in enumerate(block)
                        if any(r["decision"] == "budget" for r in rows)
                    ]
                    ax.scatter(
                        xx[timeout], med[timeout], marker="x", s=56, color=colors[arm], zorder=4
                    )
        top, bottom = axes[:, i]
        top.set_title(f"{ns}\n{what}", fontsize=11, fontweight="bold", loc="left", pad=9)
        top.axhline(1, lw=1, ls="--", color="#475466", alpha=0.8)
        bottom.axhline(4000, lw=1, ls="--", color="#475466", alpha=0.8)
        bottom.set_xticks(x, [str(d) for d in DEPTHS])
        bottom.set_xlabel("Circuit depth")
        for ax in (top, bottom):
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:g}"))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.18)
            ax.tick_params(labelsize=9)
    axes[0, 0].set_ylabel("Guarded error (%)")
    axes[1, 0].set_ylabel("Solver time (ms)")
    axes[0, 0].set_ylim(1.0e-4, 1.0e2)
    axes[1, 0].set_ylim(0.8, 1.0e4)
    axes[0, 0].set_yticks([0.0001, 0.001, 0.01, 0.1, 1, 10, 100])
    axes[1, 0].set_yticks([1, 10, 100, 1000, 10000])
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        ncol=3,
        bbox_to_anchor=(0.99, 1.0),
        frameon=False,
    )
    fig.text(0.08, 0.955, "Isolated updates at fixed CMI loss", fontsize=14, fontweight="bold")
    fig.subplots_adjust(left=0.08, right=0.987, top=0.79, bottom=0.12, hspace=0.17, wspace=0.13)
    fig.savefig(HERE / "depth.png", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    results, repeats = records()
    rows, failures = cluster_rows(results)
    timing = timing_table(repeats)
    save(HERE / "diagnostics.csv", list(diagnostics(results)))
    save(HERE / "summary.csv", list(scorecard(results)))
    save(HERE / "failures.csv.gz", failures)
    save(HERE / "clusters.csv", rows)
    save(HERE / "timing.csv", timing)
    for key in dict.fromkeys((r["case"], r["mode"], r["group"]) for r in rows):
        subset = [r for r in rows if (r["case"], r["mode"], r["group"]) == key]
        print(
            *key,
            {
                arm: sum(r["passed"] for r in subset if r["arm"] == arm)
                for arm in sorted(set(r["arm"] for r in subset))
            },
        )
    print("Failure breakdown", Counter((r["group"], r["arm"], r["reason"]) for r in failures))
    chart(results)


if __name__ == "__main__":
    main()
