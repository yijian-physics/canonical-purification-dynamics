"""Overview plots from audited records. Costs use solver timers."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from .audit import table, DATA, HERE

TC = np.log(2.0)
navy, teal, amber, red, gray = "#37558f", "#007769", "#ba670f", "#bb3153", "#778496"


def get(q, k):
    return np.array([float(r[k]) for r in q])


def finish(f, name):
    f.tight_layout(pad=1.3)
    f.savefig(HERE / (name + ".png"), dpi=155)
    plt.close(f)


def axes(ax, title, x, y):
    ax.set_title(title, loc="left", pad=9)
    ax.set(xlabel=x, ylabel=y)
    ax.grid(axis="y", alpha=0.18)


def line(ax, x, y, label, c, m="o"):
    ax.plot(x, y, color=c, marker=m, ms=4, lw=1.6, label=label)


def sizes():
    rows = table(HERE / "runs.csv")
    passed = [r for r in rows if r["status"] == "pass" and r["V"] == "0.5"]
    candidates = [r for r in passed if r["group"] == "sweep" and r["arm"] != "new"]
    trials = [
        min(
            (r for r in candidates if int(r["n"]) == n),
            key=lambda x: (x["w"], x["r"], float(x["cost"])),
        )
        for n in sorted(set(int(r["n"]) for r in candidates))
    ]
    ns = get(trials, "n")
    final = sorted(
        [
            x
            for x in table(HERE / "clocks.csv")
            if x["group"] == "final" and x["phase"] == "B" and x["V"] == "0.5" and x["t"] == "0.01"
        ],
        key=lambda x: int(x["n"]),
    )
    grid = table(HERE / "ranked_runs/clocks.csv")
    ranked = [r for r in grid if r["V"] == "0.5" and r["t"] == "0.01" and r["status"] == "pass"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.1, 3.95))
    axes(a, "Passing fixed windows", "Spin sites", "Physical sites queried")
    for key, label, col, m in [("w", "Gate", navy, "o"), ("r", "Fit", amber, "s")]:
        line(a, ns, get(trials, key), label, col, m)
    a.set_ylim(2.5, 7)
    a.legend(frameon=False, loc="lower right")
    axes(b, "Fraction of chain", "Natural log of spin sites", "Window / N")
    for key, label, col, m in [("w_frac", "Gate", navy, "o"), ("r_frac", "Fit", amber, "s")]:
        line(b, np.log(ns), get(trials, key), label, col, m)
    axes(c, "Through t = 0.01", "Spin sites", "A and both B layers (s)")
    line(c, get(final, "n"), get(final, "total"), "Adaptive", teal)
    line(c, ns, get(trials, "cost"), "Fixed", navy, "s")
    line(c, get(ranked, "n"), get(ranked, "amortized_s"), "Ranked", amber, "D")
    missed = [r for r in grid if r["V"] == "0.5" and r["t"] == "0.01" and r["status"] != "pass"]
    c.scatter(
        get(missed, "n"), get(missed, "amortized_s"), marker="x", s=40, color=red, label="Stopped"
    )
    c.set_yscale("log")
    c.legend(frameon=False, ncol=2, fontsize=8, loc="lower right", columnspacing=0.8)
    for ax in [a, c]:
        ax.set_xticks([5, 17, 33, 49, 65])
    finish(fig, "sizes")


def transition():
    d = table(HERE / "clocks.csv")
    f = [r for r in d if r["group"] == "final" and r["n"] == "7" and r["V"] == "0.5"]
    old = [r for r in d if r["group"] == "grid" and r["id"] == "7_0.5_4-6-32" and r["phase"] == "B"]
    rank = [r for r in table(HERE / "ranked_runs/clocks.csv") if r["n"] == "7" and r["V"] == "0.5"]
    a, b = [[r for r in f if r["phase"] == k] for k in ["A", "B"]]
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.1))
    e, c, g, h = axs.flat
    for ax in e, c:
        ax.axvline(0, lw=1, color=gray, ls=":")
    axes(e, "Seven spins at V = 0.5", "Time relative to ln 2", "Guarded error (%)")
    for q, k, label, col, m in [
        (a, "upper", "Adaptive A", navy, "o"),
        (b, "prefix_peak", "Adaptive B", teal, "s"),
        (rank, "upper", "Ranked A+B to date", amber, "D"),
    ]:
        line(e, get(q, "t") - TC, 100 * get(q, k), label, col, m)
    e.axhline(1, lw=1, ls="--", color=red)
    e.set_yscale("log")
    e.legend(fontsize=8, frameon=False, loc="lower right")
    axes(c, "Cumulative solver cost", "Time relative to ln 2", "A and all B to date (s)")
    for q, k, label, col in [
        (old, "total", "Fixed 4/6", navy),
        (b, "total", "Adaptive", teal),
        (rank, "amortized_s", "Ranked", amber),
    ]:
        line(c, get(q, "t") - TC, get(q, k), label, col)
    c.legend(fontsize=8, frameon=False, loc="upper left")
    z = table(DATA / "natural_0.5.csv.gz")
    axes(
        g,
        "Exact input and numerical history",
        "CMI loss at the chosen support (nats)",
        "Signed distance",
    )
    for key, label, col in [
        ("connected", "Connected", red),
        ("implemented", "Applied on exact input", amber),
        ("refit", "Refit on exact input", teal),
        ("best", "Optimum", navy),
    ]:
        g.scatter(
            np.maximum(1e-13, get(z, "loss")),
            np.maximum(1e-8, get(z, key)),
            s=8,
            c=col,
            label=label,
            alpha=0.75,
        )
    g.axhline(0.01, lw=1, ls="--", color=red)
    g.set(xscale="log", yscale="log")
    g.legend(frameon=True, framealpha=0.96, fontsize=7, loc="lower center")
    axes(
        h, "Local update cost", "CMI loss at common width four (nats)", "Fit, apply and split (ms)"
    )
    for k, col in [("A", navy), ("B", teal)]:
        q = [r for r in z if r["phase"] == k]
        h.scatter(
            np.maximum(1e-13, get(q, "common_loss")),
            1000 * get(q, "fit_and_apply_s"),
            s=13,
            c=col,
            label=k,
            alpha=0.72,
        )
    h.set(xscale="log", yscale="log")
    h.legend(frameon=False)
    finish(fig, "through")


def precision():
    x = table(HERE / "clocks.csv")
    z = table(HERE / "runs.csv")
    f, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9))
    axes(a, "17-site spin endpoints", "Physical time", "Signed distance (%)")
    q = [r for r in x if r["id"] == "17_0.5_new" and r["group"] == "final" and r["phase"] == "A"]
    ts = get(q, "t")
    vals = get(q, "error")
    upper = get(q, "upper")
    extra = table(DATA / "refinement.csv")
    upper[-4:] = get(extra, "upper")
    upper[-1] = float(extra[-1]["raw"]) + float(table(DATA / "weighted27.csv")[0]["total"]) + 2e-6
    line(a, ts, 100 * vals, "Raw", navy)
    line(a, ts, 100 * upper, "Tightened upper bound", teal)
    a.fill_between(ts, 100 * np.maximum(0, 2 * vals - upper), 100 * upper, color=teal, alpha=0.12)
    a.axhline(1, lw=1, ls="--", color=red)
    a.legend(frameon=False, fontsize=8)
    axes(b, "Nine-site A+B through 0.2", "Solver time (s)", "Guarded peak (%)")
    for r in z:
        if r["group"] == "early":
            xx, yy = float(r["cost"]), 100 * float(r["upper"])
            b.scatter(xx, yy, c=red, marker="x", s=50)
            b.annotate(
                r["arm"].replace("new", "Adaptive V1"),
                (xx, yy),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=8,
            )
    v2 = next(
        r
        for r in x
        if r["group"] == "final"
        and r["id"] == "9_0.5_new"
        and r["phase"] == "B"
        and r["t"] == "0.2"
    )
    point = (float(v2["total"]), 100 * float(v2["through_upper"]))
    b.scatter(*point, marker="x", s=50, c=red)
    b.annotate("Adaptive V2", point, xytext=(-26, -15), textcoords="offset points", fontsize=8)
    for rows, k, label in [
        (x, "total", "Global fit"),
        (table(HERE / "ranked_runs/clocks.csv"), "amortized_s", "Ranked"),
    ]:
        if rows is x:
            r = next(
                r
                for r in rows
                if r["group"] == "grid"
                and r["id"] == "9_0.5_8-9-80"
                and r["t"] == "0.2"
                and r["phase"] == "B"
            )
        else:
            r = next(r for r in rows if r["n"] == "9" and r["V"] == "0.5" and r["t"] == "0.2")
        xx, yy = float(r[k]), 100 * float(r["through_upper" if rows is x else "upper"])
        b.scatter(xx, yy, c=teal, s=36)
        b.annotate(
            label,
            (xx, yy),
            xytext=(-46, -10) if label == "Global fit" else (4, 6),
            textcoords="offset points",
            fontsize=8,
        )
    b.set(xscale="log", yscale="log", ylim=(0.15, 65), xlim=(0.53, 175))
    b.axhline(1, lw=1, ls="--", color=red)
    finish(f, "precision")


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#a9b9c5",
            "text.color": "#1d3245",
        }
    )
    sizes()
    transition()
    precision()
