"""Reconcile pump journals and compare complete paths at fixed signed-root targets."""

import csv, gzip, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "results"


def collect():
    data = []
    for path in sorted(OUT.glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            d = json.load(f)
        s = d["summary"]
        rows = d["rows"]
        accepted = [r for r in rows if r["accepted"]]
        times = [r["t"] for r in accepted]
        assert times[0] == 0 and all(a < b for a, b in zip(times, times[1:])), path
        assert times[-1] == s["reached"] and (times[-1] == s["T"]) == s["complete"], (
            path
        )
        upper = max(r["score"]["upper"] for r in accepted)
        lower = max(r["score"]["lower"] for r in accepted)
        assert np.isclose(upper, s["peak_upper"], rtol=1e-12, atol=1e-13), path
        assert np.isclose(lower, s["peak_lower"], rtol=1e-12, atol=1e-13), path
        stages = [z for r in rows for z in r.get("stages", []) if not z.get("reused")]
        a, c = d["adapter"], d["config"]
        profile = {
            k: sum(z.get(k, 0) for z in stages)
            for k in (
                "frame_seconds",
                "source_seconds",
                "predictor_seconds",
                "solve_seconds",
                "force_round_seconds",
                "force_audit_seconds",
            )
        }
        model = dict(
            n=a["n"],
            gamma=a["gamma"],
            T=s["T"],
            case=s["case"],
            complete=s["complete"],
            reached=s["reached"],
            peak_lower=lower,
            peak_upper=upper,
            terminal_upper=s["terminal_upper"],
            peak_bond=s["peak_bond"],
            last_bond=accepted[-1]["bond"],
            evolution_seconds=s["evolution_seconds"],
            scoring_seconds=s["scoring_seconds"],
            atol=c["atol"],
            cap=c["max_cap"],
            work_factor=c["work_factor"],
            iterations=(
                a["correction"]["iterations"]
                if a["mode"] == "range"
                else c["solver"]["iterations"]
            ),
            range_iterations=a["correction"]["iterations"],
            gmres_iterations=c["solver"]["iterations"],
            predictor_kind=a.get("predictor_kind", "legacy"),
            trust=a["correction"].get("trust", 0.15),
            range_start=a["correction"].get("range_start", True),
            mode=a["mode"],
            state_tol=a.get("state_tol", 0),
            force_tol=a.get("force_tol", 0),
            skip_unused_source=a.get("skip_unused_source", False),
            direct_round=a.get("direct_round", False),
            real_action=a.get("real_action", False),
            support=a["support"],
            steps=len(accepted) - 1,
            rejected=sum(not r["accepted"] and "proposed" in r for r in rows),
            force_calls=len(stages),
            matvecs=sum(z.get("matvecs", 0) for z in stages),
            coordinates=max((z.get("dimension", 0) for z in stages), default=0),
            pair_operator_bond=max(
                (
                    z["predictor_operator_bond"]
                    for z in stages
                    if "predictor_operator_bond" in z
                ),
                default="",
            ),
            max_dt=c["max_dt"],
            issue=s["issue"],
            **profile,
        )
        data.append(model)
    return data


def write(name, rows):
    if not rows:
        return
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def frontiers(rows):
    old = list(
        csv.DictReader((HERE.parent / "unified_siip/results/trajectories.csv").open())
    )
    result = []
    for n, g, T in sorted({(r["n"], r["gamma"], r["T"]) for r in rows}):
        group = [r for r in rows if (r["n"], r["gamma"], r["T"]) == (n, g, T)]
        for target in (0.001, 0.01):
            passing = [r for r in group if r["complete"] and r["peak_upper"] <= target]
            best = min(passing, key=lambda r: r["evolution_seconds"], default={})
            baseline = [
                r
                for r in old
                if r["model"] == "pump"
                and int(r["n"]) == n
                and float(r["rate"]) == g
                and float(r["T"]) == T
                and r["complete"] == "True"
                and float(r["peak_upper"]) <= target
            ]
            prior = min(baseline, key=lambda r: float(r["seconds"]), default={})
            result.append(
                dict(
                    n=n,
                    gamma=g,
                    T=T,
                    target=target,
                    tested=len(group),
                    passes=len(passing),
                    proven_misses=sum(r["peak_lower"] > target for r in group),
                    incomplete=sum(not r["complete"] for r in group),
                    unresolved_complete=sum(
                        r["complete"] and r["peak_lower"] <= target < r["peak_upper"]
                        for r in group
                    ),
                    best_case=best.get("case", ""),
                    predictor_kind=best.get("predictor_kind", ""),
                    upper=best.get("peak_upper", ""),
                    bond=best.get("peak_bond", ""),
                    seconds=best.get("evolution_seconds", ""),
                    observer_seconds=best.get("scoring_seconds", ""),
                    prior_case=prior.get("case", ""),
                    prior_seconds=prior.get("seconds", ""),
                )
            )
    return result


def figures(rows, targets):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, eps in zip(axes, (0.001, 0.01)):
        for gamma, color, label in (
            (0.0, "#cc6677", "original"),
            (1.0, "#228833", "onsite gain"),
        ):
            group = [
                r
                for r in targets
                if r["gamma"] == gamma
                and r["T"] == 24
                and r["target"] == eps
                and r["passes"]
            ]
            ax.plot(
                [r["n"] for r in group],
                [r["seconds"] for r in group],
                "o-",
                color=color,
                label=label,
            )
        ax.set_title(f"T=24, global target {eps:g}")
        ax.set_xlabel("Physical sites")
        ax.set_yscale("log")
        ax.grid(alpha=0.2)
        ax.legend()
    axes[0].set_ylabel("Best measured evolution time (s)")
    fig.suptitle(
        "Complete trajectories only; every accepted endpoint scored", fontsize=11
    )
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures/fixed_accuracy.png", dpi=180)
    plt.close(fig)
    ranks = list(csv.DictReader((OUT / "representation_summary.csv").open()))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, eps in zip(axes, (0.001, 0.01)):
        for gamma, color, label in (
            (0.0, "#cc6677", "original"),
            (1.0, "#228833", "onsite gain"),
        ):
            group = [
                r
                for r in ranks
                if float(r["gamma"]) == gamma and float(r["target"]) == eps
            ]
            ax.fill_between(
                [int(r["n"]) for r in group],
                [int(r["necessary"]) for r in group],
                [int(r["sufficient"]) for r in group],
                alpha=0.2,
                color=color,
                label=label + " reference bracket",
            )
            passes = [
                r
                for r in targets
                if r["gamma"] == gamma
                and r["T"] == 24
                and r["target"] == eps
                and r["passes"]
            ]
            ax.plot(
                [r["n"] for r in passes],
                [r["bond"] for r in passes],
                "o--",
                color=color,
                label=label + " evolved bond",
            )
        ax.set_title(f"Global target {eps:g}")
        ax.set_xlabel("Physical sites")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Bond dimension")
    fig.suptitle(
        "Reference rank on sampled times versus successful path storage", fontsize=11
    )
    fig.tight_layout()
    fig.savefig(HERE / "figures/representation_overhead.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    cases = (
        (
            ("final_n8_g0", "N8", "#4477aa"),
            ("fast_predict_n16_g0", "N16", "#228833"),
            ("refined_n32_g0", "N32", "#cc6677"),
        ),
        (
            ("cap24_n16_g1", "N16", "#228833"),
            ("cap24_n32_g1", "N32", "#cc6677"),
            ("pruned_n64_g1", "N64, incomplete", "#aa3377"),
        ),
    )
    for ax, selected, target, title in zip(
        axes, cases, (0.01, 0.001), ("Original pump", "Independent onsite gain γ=1")
    ):
        for tag, label, color in selected:
            with gzip.open(OUT / (tag + ".json.gz"), "rt") as handle:
                d = json.load(handle)
            receipts = [r for r in d["rows"] if r["accepted"] and r["t"] > 0]
            ts = [r["t"] for r in receipts]
            low = [max(r["score"]["lower"], 1e-9) for r in receipts]
            high = [r["score"]["upper"] for r in receipts]
            ax.fill_between(ts, low, high, color=color, alpha=0.12)
            ax.plot(
                ts,
                high,
                color=color,
                label=label,
                linestyle="-" if d["summary"]["complete"] else "--",
            )
            if not d["summary"]["complete"]:
                ax.plot(ts[-1], high[-1], "x", color=color)
        ax.axhline(target, color="black", linestyle=":", label=f"Target {target:g}")
        ax.set(xscale="log", yscale="log", xlabel="Physical time", title=title)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Global signed-root error interval")
    fig.suptitle(
        "Root evolved from vacuum; shaded intervals include reference truncation",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(HERE / "figures/signed_path.png", dpi=180)
    plt.close(fig)
    late_cases = ("long_n32_g0_complete", "relaxed_dt_n32_g0")
    if all((OUT / (case + ".json.gz")).exists() for case in late_cases):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for case, color in zip(late_cases, ("#4477aa", "#cc6677")):
            with gzip.open(OUT / (case + ".json.gz"), "rt") as handle:
                d = json.load(handle)
            receipts = [r for r in d["rows"] if r["accepted"] and r["t"] > 24]
            label = f"max dt={d['config']['max_dt']:g}"
            if not d["summary"]["complete"]:
                label += " (incomplete)"
            ts = [r["t"] for r in receipts]
            axes[0].plot(
                ts, [r["score"]["upper"] for r in receipts], color=color, label=label
            )
            axes[1].step(
                ts, [r["h"] for r in receipts], where="pre", color=color, label=label
            )
        axes[0].axhline(0.01, color="black", linestyle=":", label="Global target .01")
        axes[0].set_ylabel("Signed-root error upper bound")
        axes[1].set_ylabel("Accepted physical step")
        for ax in axes:
            ax.set_xlabel("Physical time")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        fig.suptitle(
            "Original N32, bond44: late-time step-ceiling ablation", fontsize=11
        )
        fig.tight_layout()
        fig.savefig(HERE / "figures/late_time.png", dpi=180)
        plt.close(fig)


def main():
    rows = collect()
    write("trajectories.csv", rows)
    targets = frontiers(rows)
    write("accuracy_targets.csv", targets)
    figures(rows, targets)
    print(
        json.dumps(
            dict(
                journals=len(rows),
                complete=sum(r["complete"] for r in rows),
                target_groups=len(targets),
                passing_groups=sum(bool(r["passes"]) for r in targets),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
