"""Reconcile completed paths, fixed-target costs, and bounded failures.

No timing in this analysis is fed back into an evolution. Global means signed
Frobenius error of the entire root, maximized over all accepted endpoints.
"""

import csv
import gzip
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "results"
TARGETS = (1e-3, 1e-2)


def read_rows():
    rows = []
    for path in sorted(OUT.rglob("*.json.gz")):
        if path.parent.name == "spin":
            model = "spin"
        elif path.name.startswith("ring_"):
            model = "ring"
        elif path.name.startswith("pump_"):
            model = "pump"
        else:
            continue
        with gzip.open(path, "rt") as f:
            data = json.load(f)
        s, c = data["summary"], data["config"]
        records = data.get("rows", data.get("records", []))
        accepted = [r for r in records if r.get("accepted")]
        times = [r["t"] for r in accepted]
        if not times or times[0] != 0 or any(b <= a for a, b in zip(times, times[1:])):
            raise AssertionError(("invalid accepted clock", path))
        if times[-1] != s["reached"] or bool(times[-1] == s["T"]) != s["complete"]:
            raise AssertionError(("summary clock mismatch", path))
        if model == "ring":
            scores = data["scores"]
            if len(scores) != len(accepted) or [q["t"] for q in scores] != times:
                raise AssertionError(("ring score coverage", path))
            lower = max(
                (q.get("signed", q.get("translation_lower", 0)) for q in scores)
            )
            upper = (
                max(q["signed"] for q in scores)
                if all("signed" in q for q in scores)
                else None
            )
            rate, seconds, offline = s["alpha"], s["seconds"], s["offline_seconds"]
            bond = s["largest_bond"]
        else:
            if any("score" not in r for r in accepted):
                raise AssertionError(("missing score", path))
            lower = max(r["score"]["lower"] for r in accepted)
            upper = max(r["score"]["upper"] for r in accepted)
            rate, seconds = s["gamma"], s["evolution_seconds"]
            offline = s.get("reference_seconds", s.get("scoring_seconds", 0))
            bond = s["peak_bond"]
        reported = s.get("peak_upper", s.get("peak"))
        if upper is not None and not np.isclose(
            upper, reported, rtol=1e-10, atol=1e-13
        ):
            raise AssertionError(("peak mismatch", path))
        stages = [z for r in records for z in r.get("stages", [])]
        rows.append(
            dict(
                model=model,
                rate=rate,
                n=s["n"],
                case=s["case"],
                T=s["T"],
                reached=s["reached"],
                complete=s["complete"],
                peak_lower=lower,
                peak_upper=upper,
                seconds=seconds,
                offline_seconds=offline,
                steps=len(accepted) - 1,
                rejected=sum(
                    not r.get("accepted") and "proposed" in r for r in records
                ),
                stop_markers=sum(
                    not r.get("accepted") and "proposed" not in r for r in records
                ),
                bond=bond,
                atol=c["atol"],
                initial_cap=c["cap"],
                max_cap=c["max_cap"],
                work_factor=c["work_factor"],
                krylov=c["solver"]["iterations"],
                rtol=c["solver"]["rtol"],
                time_first=c.get("time_first", False),
                positivity=c["positivity"],
                sign_limit=c.get("positivity_tol", c["atol"]) or 10 * c["atol"],
                adaptive_bond=c["adaptive_bond"],
                adaptive_time=c["adaptive_time"],
                integrator=c["integrator"],
                force_calls=sum(not z.get("reused", False) for z in stages),
                matvecs=sum(z.get("matvecs", 0) for z in stages),
                source=str(path.relative_to(HERE)),
            )
        )
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def matched_targets(rows):
    result = []
    groups = sorted({(r["model"], r["rate"], r["n"], r["T"]) for r in rows})
    old = list(
        csv.DictReader(
            (HERE.parent / "offcritical_siip/results/trajectory_comparison.csv").open()
        )
    )
    for model, rate, n, T in groups:
        group = [
            r
            for r in rows
            if (r["model"], r["rate"], r["n"], r["T"]) == (model, rate, n, T)
        ]
        for target in TARGETS:
            passing = [
                r
                for r in group
                if r["complete"]
                and r["peak_upper"] is not None
                and r["peak_upper"] <= target
            ]
            best = min(passing, key=lambda r: r["seconds"], default={})
            historical = [
                r
                for r in old
                if r["model"] == model
                and float(r["rate"]) == rate
                and int(r["n"]) == n
                and float(r["T"]) == T
                and r["complete"] == "True"
                and r["peak_upper"]
                and float(r["peak_upper"]) <= target
                and r["evidence"] in ("every endpoint", "binary64 gate", "outward")
            ]
            baseline = min(
                historical, key=lambda r: float(r["timed_seconds"]), default={}
            )
            result.append(
                dict(
                    model=model,
                    rate=rate,
                    n=n,
                    T=T,
                    target=target,
                    tested=len(group),
                    passes=len(passing),
                    missed=sum(r["peak_lower"] > target for r in group),
                    incomplete=sum(not r["complete"] for r in group),
                    unresolved_complete=sum(
                        r["complete"]
                        and r["peak_lower"] <= target
                        and (r["peak_upper"] is None or r["peak_upper"] > target)
                        for r in group
                    ),
                    best_case=best.get("case", ""),
                    peak_upper=best.get("peak_upper", ""),
                    seconds=best.get("seconds", ""),
                    offline_seconds=best.get("offline_seconds", ""),
                    bond=best.get("bond", ""),
                    steps=best.get("steps", ""),
                    matvecs=best.get("matvecs", ""),
                    old_case=baseline.get("case", ""),
                    old_peak=baseline.get("peak_upper", ""),
                    old_evolution_and_online_seconds=baseline.get("timed_seconds", ""),
                )
            )
    return result


def plots(rows, frontiers):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7), sharex="col")
    colors = {
        0.15: "#4477aa",
        0.3: "#66ccee",
        0.44: "#cc6677",
        0.8: "#228833",
        0.0: "#cc6677",
        1.0: "#228833",
    }
    for column, model in enumerate(("ring", "pump", "spin")):
        for line, target in enumerate(TARGETS):
            ax = axes[line, column]
            for rate in sorted({r["rate"] for r in rows if r["model"] == model}):
                selected = [
                    r
                    for r in frontiers
                    if r["model"] == model
                    and r["rate"] == rate
                    and r["T"] == 8
                    and r["target"] == target
                    and r["passes"]
                ]
                label = (
                    f"α={rate:g}"
                    if model == "ring"
                    else ("original" if rate == 0 else "onsite γ=1")
                )
                ax.plot(
                    [r["n"] for r in selected],
                    [r["seconds"] for r in selected],
                    "o-",
                    label=label,
                    color=colors[rate],
                )
            ax.set_yscale("log")
            ax.set_ylim(0.5, 1000)
            ax.grid(alpha=0.25)
            ax.set_title(
                f"{model.upper() if model != 'spin' else 'S120'}, global target {target:g}"
            )
            if column == 0:
                ax.set_ylabel("Best measured evolution time (s)")
            if line == 1:
                ax.set_xlabel("Physical sites")
            if line == 0:
                ax.legend(fontsize=8)
    fig.suptitle(
        "Completed paths from preparation through T=8; every accepted endpoint scored",
        fontsize=12,
    )
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures/matched_cost.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for ax, model in zip(axes, ("ring", "pump", "spin")):
        for completed, marker in [(True, "o"), (False, "x")]:
            subset = [
                r
                for r in rows
                if r["model"] == model
                and r["T"] == 8
                and r["complete"] == completed
                and r["peak_upper"] is not None
            ]
            ax.scatter(
                [max(r["peak_upper"], 1e-9) for r in subset],
                [r["seconds"] for r in subset],
                marker=marker,
                s=22,
                alpha=0.6,
                label="T=8 complete" if completed else "prefix only",
            )
        for t in TARGETS:
            ax.axvline(t, color="gray", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Peak signed error (upper)")
        ax.set_title(model.upper() if model != "spin" else "S120")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Evolution time (s)")
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Attempted T=8 paths across sizes and controls; prefixes do not establish a pass",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(HERE / "figures/all_attempts.png", dpi=180)
    plt.close(fig)


def main():
    rows = read_rows()
    write_csv(OUT / "trajectories.csv", rows)
    frontiers = matched_targets(rows)
    write_csv(OUT / "accuracy_targets.csv", frontiers)
    plots(rows, frontiers)
    print(
        json.dumps(
            dict(
                trajectories=len(rows),
                completed=sum(r["complete"] for r in rows),
                groups=len(frontiers) // len(TARGETS),
                passes={
                    str(t): sum(r["passes"] > 0 for r in frontiers if r["target"] == t)
                    for t in TARGETS
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
