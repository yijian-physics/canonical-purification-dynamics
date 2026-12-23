"""Regenerate the control panels from the audited first trials."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def panel():
    with (HERE / "summary.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["passed"] == "True"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.1, 4.25), layout="constrained")
    teal, orange, navy, green = ("#0b776e", "#c3562b", "#385686", "#85823a")
    for key, color, marker, label in [
        ("stock", navy, "o", "Stock orbit"),
        ("relaxed-off", orange, "^", "Relaxed projected"),
        ("new-off", teal, "s", "Candidate projected"),
    ]:
        values = sorted(
            (int(r["half"]), float(r["seconds"])) for r in rows if r["half"] and r["arm"] == key
        )
        a.plot(*zip(*values), marker=marker, color=color, label=label, ms=5)
    a.set(
        xticks=sorted({int(r["half"]) for r in rows if r["half"]}),
        xlabel="Sites in each half",
        yscale="log",
        ylabel="Solver wall time (s)",
    )
    a.set_title("Joined halves", loc="left", weight="bold")
    for key, color, marker, label in [
        ("legacy", navy, "o", "Legacy, ≈0"),
        ("low", green, "^", "Low, 0.000049"),
        ("high", orange, "s", "High, 0.103581"),
    ]:
        values = [
            (int(r["initial"]), float(r["seconds"]))
            for r in rows
            if r["mode"] == key and r["arm"] == "stock"
        ]
        b.scatter(
            *zip(*values),
            marker=marker,
            s=52,
            edgecolor="white",
            linewidth=0.5,
            color=color,
            label=label,
        )
    b.set(
        xlabel="Effective input rank at 1% relative tail",
        yscale="log",
        ylabel="Stock wall time (s)",
    )
    b.set_title("Padded exterior controls", loc="left", weight="bold")
    for ax, title in ((a, None), (b, r"Four-site loss $L_4$ (nats)")):
        ax.legend(
            loc="lower right" if ax is a else "upper left",
            title=title,
            frameon=False,
            fontsize=9,
            title_fontsize=9,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(HERE / "controls.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    panel()
