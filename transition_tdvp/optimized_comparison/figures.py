"""Regenerate the study's comparative figures from committed journals and score tables."""

from collections import defaultdict
import gzip
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .comparison import DATA, read

FIG = DATA.parent / "figures"
ARMS = ("S-PCG", "S-II-P")
COLORS = {"S-PCG": "#af5528", "S-II-P": "#196b82"}
MODELS = ("ring", "pump", "S120")
TITLES = {
    "ring": "Odd SWSSB ring",
    "pump": "Fermion pump",
    "S120": "S120 spin interval",
}


def positive(x):
    return np.maximum(x, 1e-16)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def points(r):
    folder = {"ring": "ring", "pump": "pump", "S120": "spin"}[r["model"]]
    with gzip.open(DATA / folder / (r["case"] + ".json.gz"), "rt") as f:
        q = json.load(f)
    return q.get("scored", q.get("scores"))


def chosen_pair(rows, model, n, T, cap=None):
    """Pick the complete matched pair minimizing the worse arm's observed upper peak."""
    scope = "checkpoints" if model == "pump" and n > 6 else "accepted steps"
    predictor = "Gaussian assisted" if model == "pump" else "unassisted"
    pairs = defaultdict(dict)
    for r in rows:
        if (
            r["model"] != model
            or int(r["n"]) != n
            or float(r["horizon"]) != T
            or r["status"] != "complete"
            or r["mode"] != "fast"
        ):
            continue
        if (
            r["scope"] != scope
            or r["predictor"] != predictor
            or (model == "ring" and float(r["rate"]) != 0.44)
        ):
            continue
        if cap is not None and int(r["cap"]) != cap:
            continue
        pair = pairs[(r["family"], r["mesh"])]
        old = pair.get(r["arm"])
        if old is None or (int(r["repeat"]), r["case"]) < (
            int(old["repeat"]),
            old["case"],
        ):
            pair[r["arm"]] = r
    feasible = [v for v in pairs.values() if all(a in v for a in ARMS)]
    best = min(
        feasible,
        key=lambda arms: max(float(r["peak_hi"]) for r in arms.values()),
        default={},
    )
    return best, scope


def trajectories(rows):
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.8), constrained_layout=True)
    for col, (m, small, stress) in enumerate(
        zip(
            MODELS,
            ((8, 8, None), (4, 16, None), (4, 32, None)),
            ((8, 8, 4), (8, 64, None), (6, 32, None)),
        )
    ):
        for k, case in enumerate((small, stress)):
            ax = axs[k, col]
            n, T, cap = case
            pair, scope = chosen_pair(rows, m, n, T, cap)
            for arm, r in pair.items():
                ps = points(r)
                t = np.array([p["t"] for p in ps])
                lo = np.array([p["lower"] for p in ps])
                hi = np.array([p["upper"] for p in ps])
                ax.plot(
                    t,
                    positive(hi),
                    color=COLORS[arm],
                    ls="-" if arm == ARMS[0] else "--",
                    label=arm,
                )
                ax.fill_between(
                    t, positive(lo), positive(hi), color=COLORS[arm], alpha=0.15
                )
            if not pair:
                ax.text(
                    0.5,
                    0.5,
                    "No completed matched pair",
                    ha="center",
                    transform=ax.transAxes,
                )
            ax.set(
                yscale="log",
                title=f"{TITLES[m]} · N={n}"
                + (f", cap {cap}" if cap else "")
                + f"\n{scope}",
                xlabel="Physical time",
                ylabel="Signed-root error",
            )
            ax.set_xscale("symlog", linthresh=0.002)
            ax.set_xlim(0, T)
            ax.set_xticks([0, 0.001, 0.01, 0.1, 1] + ([10] if T >= 10 else []))
            ax.set_xticklabels(
                ["0", "0.001", "0.01", "0.1", "1"] + (["10"] if T >= 10 else [])
            )
            ax.grid(alpha=0.2)
            if pair:
                ax.legend(fontsize=8)
    save(fig, "trajectories.png")


def pareto(rows):
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.8), constrained_layout=True)
    for col, (model, n, T) in enumerate(zip(MODELS, (8, 4, 4), (8, 16, 32))):
        for row, quantity in enumerate(("seconds", "rss")):
            ax = axs[row, col]
            for arm in ARMS:
                matched = [
                    r
                    for r in rows
                    if r["model"] == model
                    and int(r["n"]) == n
                    and float(r["horizon"]) == T
                    and r["arm"] == arm
                    and r["mode"] == "fast"
                    and r["scope"] == "accepted steps"
                    and (model != "ring" or float(r["rate"]) == 0.44)
                ]
                for tier in sorted({r["predictor"] for r in matched}):
                    xs = []
                    ys = []
                    for r in matched:
                        if r["predictor"] != tier:
                            continue
                        e = float(r["peak_hi"])
                        cost = float(r[quantity])
                        if e <= 0 or cost <= 0:
                            continue
                        if r["status"] != "complete":
                            ax.scatter(
                                e, cost, c=COLORS[arm], marker="x", s=24, alpha=0.55
                            )
                            continue
                        xs.append(e)
                        ys.append(cost)
                    ax.scatter(xs, ys, s=15, color=COLORS[arm], alpha=0.4)
                    limit = np.inf
                    front = []
                    for e, c in sorted(zip(xs, ys)):
                        if c < limit:
                            front.append((e, c))
                            limit = c
                    if front:
                        x, y = zip(*front)
                        label = f"{arm} {tier}" if model == "pump" else arm
                        ax.step(
                            x,
                            y,
                            where="post",
                            color=COLORS[arm],
                            ls="--" if tier == "Gaussian assisted" else "-",
                            label=label,
                        )
            ax.set(
                xscale="log",
                yscale="log",
                xlabel="Every-step signed error (× censored prefix)",
                ylabel="Evolution wall time (s)"
                if row == 0
                else "Process high-water RSS (MiB)",
                title=f"{TITLES[model]} · N={n}, T={T}",
            )
            ax.grid(alpha=0.22)
            ax.legend(fontsize=6)
    save(fig, "pareto.png")


def validation(rows):
    table = read(DATA / "mesh_validation.csv")
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for col, (m, T) in enumerate(zip(MODELS, (8, 16, 32))):
        ax, bx = axs[:, col]
        predictor = "Gaussian assisted" if m == "pump" else "unassisted"
        for arm in ARMS:
            base = [
                r
                for r in rows
                if r["model"] == m
                and r["arm"] == arm
                and float(r["horizon"]) == T
                and r["mode"] == "fast"
                and r["predictor"] == predictor
                and (m != "ring" or float(r["rate"]) == 0.44)
            ]
            for scope in sorted({r["scope"] for r in base}):
                label = "every step" if scope == "accepted steps" else "checkpoints"
                style = "-" if scope == "accepted steps" else ":"
                complete = defaultdict(list)
                censored = defaultdict(list)
                for r in base:
                    if r["scope"] == scope:
                        (complete if r["status"] == "complete" else censored)[
                            int(r["n"])
                        ].append(r)
                for n, rr in censored.items():
                    if n not in complete:
                        longest = max(
                            rr,
                            key=lambda r: (float(r["reached"]), -float(r["peak_hi"])),
                        )
                        hi = max(1e-16, float(longest["peak_hi"]))
                        lo = max(1e-16, float(longest["peak_lo"]))
                        ax.vlines(
                            n, lo, hi, color=COLORS[arm], alpha=0.5, linestyle=":"
                        )
                        ax.scatter(
                            n,
                            hi,
                            marker="x",
                            color=COLORS[arm],
                            s=30,
                        )
                sizes = sorted(complete)
                series = []
                for n in sizes:
                    r = min(complete[n], key=lambda r: float(r["peak_hi"]))
                    lo = float(r["peak_lo"])
                    hi = float(r["peak_hi"])
                    ax.vlines(n, max(lo, 1e-15), max(hi, 1e-15), color=COLORS[arm])
                    series.append(hi)
                if sizes:
                    ax.plot(
                        sizes,
                        series,
                        "o" + style,
                        ms=3,
                        color=COLORS[arm],
                        label=f"{arm} {label}",
                    )
                for eps, marker in ((0.001, "o"), (0.0001, "^")):
                    hits = [
                        r
                        for r in table
                        if r["model"] == m
                        and r["arm"] == arm
                        and r["scope"] == scope
                        and r["predictor"] == predictor
                        and r["stat"] == "path"
                        and r["mode"] == "fast"
                        and float(r["horizon"]) == T
                        and float(r["epsilon"]) == eps
                        and (m != "ring" or float(r["rate"]) == 0.44)
                    ]
                    if not hits:
                        continue
                    hits.sort(key=lambda r: int(r["n"]))
                    bx.plot(
                        [int(r["n"]) for r in hits],
                        [int(r["bond"]) for r in hits],
                        marker=marker,
                        color=COLORS[arm],
                        ls=style,
                        ms=4,
                        label=f"{arm} {eps:g}, {label}",
                    )
        ax.set(
            yscale="log",
            title=f"{TITLES[m]} · T={T}"
            + ("\nGaussian assisted" if m == "pump" else ""),
            ylabel="Best complete peak (× longest censored prefix)",
            xlabel="Sites",
        )
        bx.set(xlabel="Sites", ylabel="Smallest bond passing two distinct meshes")
        for axis in (ax, bx):
            axis.grid(alpha=0.2)
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=6)
    save(fig, "size_and_bond.png")


def frozen():
    r = read(DATA / "ring_frozen.csv")
    q = read(DATA / "frozen_forces.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for j, (m, n) in enumerate((("ring", 8), ("pump", 5), ("S120", 5))):
        ax = axs[j]
        for arm in ARMS:
            for metric, marker in (("identity", "x"), ("product", "o")):
                if not j:
                    data = [
                        (float(a["iteration_budget"]), float(a["error_vs_own"]))
                        for a in r
                        if int(a["n"]) == 8
                        and int(a["cap"]) == 4
                        and a["arm"] == ("A" if arm == ARMS[0] else "G")
                        and a["metric"] == metric
                    ]
                else:
                    data = [
                        (
                            float(a["requested_iterations"]),
                            float(a["relative_forward_error"]),
                        )
                        for a in q
                        if a["case"] == m.lower() + "_correlated5"
                        and a["arm"] == arm
                        and a["requested_metric"] == metric
                        and int(a["repeat_index"]) == 0
                        and a["chart_request"] == "native"
                    ]
                buckets = defaultdict(list)
                for k, e in data:
                    buckets[k].append(e)
                keys = sorted(buckets)
                ax.semilogy(
                    keys,
                    [max(1e-16, min(buckets[k])) for k in keys],
                    marker=marker,
                    color=COLORS[arm],
                    ls="-" if metric == "product" else ":",
                    label=f"{arm} {metric}",
                )
        ax.set(
            title=TITLES[m],
            xlabel="Iteration budget",
            ylabel="Force error" + (" (absolute)" if not j else " (relative)"),
        )
        ax.legend(fontsize=6)
        ax.grid(alpha=0.2)
    save(fig, "frozen.png")


def floors(rows):
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.9), constrained_layout=True)
    pump = {
        (s["case"], float(s["t"])): s for s in read(DATA / "pump" / "compression.csv")
    }
    for ax, m, n, T, t in zip(axs, MODELS, (8, 6, 6), (8, 16, 32), (8.0, 1.0, 0.125)):
        labels = set()
        for r in rows:
            if (
                r["model"] != m
                or int(r["n"]) != n
                or float(r["horizon"]) != T
                or r["mode"] != "fast"
                or m == "ring"
                and float(r["rate"]) != 0.44
            ):
                continue
            p = next((v for v in points(r) if abs(v["t"] - t) < 1e-12), None)
            if p is None:
                continue
            floor = p.get("rank_floor")
            ach = p.get("achievable", p.get("ttsvd"))
            cap = int(p.get("bond", r["cap"]))
            if m == "pump":
                extra = pump.get((r["case"], t))
                if not extra:
                    continue
                cap = int(extra["cap"])
                floor = extra["single_cut_floor"]
                ach = extra["achievable_tt"]
            arm = r["arm"]
            for value, marker, color, label in (
                (p["upper"], "o", COLORS[arm], arm),
                (floor, "v", "black", "Schmidt floor"),
                (ach, "s", "#926e14", "TT-SVD"),
            ):
                if value is None or value == "" or float(value) < 1e-14:
                    continue
                ax.scatter(
                    cap,
                    float(value),
                    c=color,
                    marker=marker,
                    s=26,
                    label=label if label not in labels else None,
                )
                labels.add(label)
        ax.set(
            title=f"{TITLES[m]} · N={n}, t={t:g}",
            yscale="log",
            xlabel="Spatial bond",
            ylabel="Signed error at observation",
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    save(fig, "compression.png")


if __name__ == "__main__":
    all_rows = read(DATA / "trajectories.csv")
    trajectories(all_rows)
    pareto(all_rows)
    validation(all_rows)
    frozen()
    floors(all_rows)
