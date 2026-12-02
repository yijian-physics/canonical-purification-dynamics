"""Generate the report's threshold, cost, convergence and timing tables."""

import gzip
import json
from .comparison import DATA, BASE, read, write


def f(x):
    if x in (None, ""):
        return "—"
    a = float(x)
    if a == 0:
        return "0"
    return f"{a:.3g}"


def mdtable(cols, rows):
    return "\n".join(
        ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def reports():
    targets = read(DATA / "matched_accuracy.csv")
    limits = read(DATA / "matched_budget.csv")
    mesh = read(DATA / "mesh_validation.csv")
    repeats = read(DATA / "repeated_timing.csv")
    sections = [
        "# Matched performance and validation\n",
        "Each row compares the same physical horizon and sampling scope. The practical tables use the fastest completed trial meeting the signed-error target in that force-predictor class. Runtime includes rejections. A minimum over tuning cases is an observed cost. Repeated trials report the median and range separately. RSS is the evolution high-water mark when available. Some older processes include post-run scoring or inherit an earlier high-water mark. The RSS provenance appears in each machine-readable comparison.\n",
    ]
    for model, T, main_n in (("ring", 8, 10), ("pump", 16, 4), ("S120", 32, 4)):

        def relevant(r):
            return (
                r["model"] == model
                and r["mode"] == "fast"
                and float(r["horizon"]) == T
                and (model != "ring" or float(r["rate"]) == 0.44)
            )

        sections.append(
            "## "
            + {
                "ring": "SWSSB ring at rate 0.44",
                "pump": "Fermion pump",
                "S120": "S120 interval",
            }[model]
            + "\n"
        )
        tiers = sorted(
            {r["predictor"] for r in targets if relevant(r) and int(r["n"]) == main_n}
        )
        sections.append(
            f"### Minimum observed time at N={main_n}, T={T}, scored at every accepted step\n"
        )
        result = []
        for tier in tiers:
            for eps in (0.01, 0.001, 0.0001, 0.00001):
                for stat in ("path", "endpoint"):
                    pair = []
                    for arm in ("S-PCG", "S-II-P"):
                        found = [
                            r
                            for r in targets
                            if relevant(r)
                            and r["scope"] == "accepted steps"
                            and int(r["n"]) == main_n
                            and r["stat"] == stat
                            and r["predictor"] == tier
                            and r["arm"] == arm
                            and float(r["epsilon"]) == eps
                            and r["case"]
                        ]
                        pair.append(
                            min(found, key=lambda r: float(r["seconds"]), default=None)
                        )
                    result.append(
                        [tier, f(eps), stat]
                        + [
                            v
                            for r in pair
                            for v in (
                                (
                                    f(r["seconds"]),
                                    f(r["rss_mib"]),
                                    r["realized_bond"] + "/" + r["work_cap"],
                                )
                                if r
                                else ("—", "—", "—")
                            )
                        ]
                    )
        sections.append(
            mdtable(
                (
                    "Predictor",
                    "Target",
                    "Score",
                    "A sec",
                    "A MiB",
                    "A bond/work cap",
                    "G sec",
                    "G MiB",
                    "G bond/work cap",
                ),
                result,
            )
            + "\n"
        )
        result = []
        for tier in tiers:
            for budget in (5, 15, 30, 60, 120, 300):
                row = [tier, budget]
                for arm in ("S-PCG", "S-II-P"):
                    z = next(
                        (
                            r
                            for r in limits
                            if relevant(r)
                            and int(r["n"]) == main_n
                            and r["arm"] == arm
                            and r["predictor"] == tier
                            and r["scope"] == "accepted steps"
                            and int(r["seconds_limit"]) == budget
                            and int(r["rss_limit_mib"]) == 512
                        ),
                        None,
                    )
                    row.append(f(z["best_peak_upper"]) if z else "—")
                result.append(row)
        sections += [
            "### Best every-step peak within 512 MiB\n",
            mdtable(("Predictor", "Wall budget (s)", "S-PCG", "S-II-P"), result) + "\n",
        ]
        result = []
        for tier in sorted({r["predictor"] for r in mesh if relevant(r)}):
            for eps in (0.01, 0.001, 0.0001, 0.00001):
                for scope in ("accepted steps", "observation grid", "checkpoints"):
                    row = [tier, f(eps), scope]
                    for arm in ("S-PCG", "S-II-P"):
                        matches = [
                            r
                            for r in mesh
                            if relevant(r)
                            and r["arm"] == arm
                            and r["scope"] == scope
                            and r["stat"] == "path"
                            and r["predictor"] == tier
                            and float(r["epsilon"]) == eps
                        ]
                        best = max(matches, key=lambda r: int(r["n"]), default=None)
                        row.append(
                            (best["n"] + " / " + best["bond"] + " / " + best["work"])
                            if best
                            else "—"
                        )
                    if any(v != "—" for v in row[3:]):
                        result.append(row)
        sections += [
            "### Largest size supported by two distinct accepted meshes\n",
            mdtable(
                (
                    "Predictor",
                    "Target",
                    "Sampling",
                    "A sites / bond / work cap",
                    "G sites / bond / work cap",
                ),
                result or [["—"] * 5],
            )
            + "\n",
        ]
        result = [
            [
                r["arm"],
                r["n"],
                f(r["horizon"]),
                r["policy"],
                r["cap"] + "/" + r["work"],
                r["count"],
                f(r["median_seconds"]),
                f(r["mad_seconds"]),
                f(r["min_seconds"]) + "–" + f(r["max_seconds"]),
                f(r["median_rss_mib"]),
                f(r["peak"]),
            ]
            for r in repeats
            if r["model"] == model
        ]
        sections += [
            "### Repeated timings\n",
            mdtable(
                (
                    "Arm",
                    "Sites",
                    "T",
                    "Series",
                    "Root/work cap",
                    "Reps",
                    "Median sec",
                    "MAD sec",
                    "Min–max sec",
                    "Median MiB",
                    "Peak",
                ),
                result or [["—"] * 11],
            )
            + "\n",
        ]
    sections.append(
        "The unassisted force class can still use the physical generator, known invariants, integrators and shared preconditioners. The Gaussian-assisted pump class uses the current root to construct an additional force proposal. Two-mesh entries require two completed trajectories in one configuration family, a mesh-parameter ratio of at least 1.3, different realized accepted time grids, and success at the stated tolerance on both. This checks the sampled target at two resolutions. A continuous-time bound or an asymptotic convergence rate requires more evidence. Censored paths record an additional flag when their prefix already violates the requested tolerance. An empty cell denotes no qualifying completed run.\n"
    )
    sections.append(
        "[Full paths](results/trajectories.csv) · [Paired physical settings and clocks](results/paired_settings.csv) · [Thresholds by predictor](results/matched_accuracy.csv) · [Budget comparisons](results/matched_budget.csv) · [Case classifications](results/classifications.csv) · [Mesh validation](results/mesh_validation.csv) · [Repeated timings](results/repeated_timing.csv)\n"
    )
    (BASE / "performance.md").write_text("\n".join(sections))


def sector():
    rows = []
    for path in sorted((DATA / "sector").glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            q = json.load(f)
        c = q["case"]
        s = q["scores"]
        peak = max(s, key=lambda r: r["error"])
        rows.append(
            dict(
                **c,
                status=q["status"],
                reached=q["reached"],
                steps=q["steps"],
                elapsed=q["elapsed"],
                peak=peak["error"],
                peak_t=peak["t"],
                end=s[-1]["error"],
                end_floor=s[-1].get("floor"),
                end_ttsvd=s[-1].get("ttsvd"),
                rss_mib=q["rss_mib"],
                archive=path.name,
            )
        )
    write("sector_summary.csv", rows)


if __name__ == "__main__":
    sector()
    reports()
