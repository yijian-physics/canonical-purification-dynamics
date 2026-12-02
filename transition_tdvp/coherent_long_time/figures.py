"""Figures of measured spatial export errors and sufficient long-time windows."""

import csv
import json
from fractions import Fraction
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
OUT = ROOT / "results"


def csvrows(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def records(name):
    return [
        json.loads(z)
        for z in (OUT / "pump" / (name + ".jsonl")).read_text().splitlines()
    ]


def main():
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.0), constrained_layout=True)
    exports = records("schmidt") + records("extended")
    for cap, color in (
        (32, "#48779b"),
        (64, "#9062a6"),
        (128, "#397952"),
        (256, "#c4773a"),
    ):
        data = sorted(
            [
                x
                for x in exports
                if x["t"] == 8.0 and x["cap"] == cap and "signed_export_upper" in x
            ],
            key=lambda x: x["n"],
        )
        if data:
            ax[0].semilogy(
                [r["n"] for r in data],
                [max(1e-14, r["signed_export_upper"]) for r in data],
                marker="o",
                color=color,
                label=f"bond {cap}",
            )
    ax[0].axhline(0.0001, c="#777", ls=":", label="target 0.0001")
    ax[0].set(
        title="Pump spatial exports, t = 8",
        xlabel="physical sites",
        ylabel="signed-root error upper bound",
    )
    windows = csvrows("late_windows.csv")
    for j, color, label in (
        (0, "#858585", "stationary root"),
        (1, "#b16733", "linear, bond 4"),
        (3, "#30618a", "cubic, bond 26"),
    ):
        z = [
            v for v in windows if int(v["degree"]) == j and float(v["target"]) == 0.0001
        ]
        ax[1].semilogx(
            [int(v["n"]) for v in z],
            [float(v["first_passing_grid_time"]) for v in z],
            "-o",
            ms=3,
            color=color,
            label=label,
        )
    ax[1].set(
        title="S120 all-future guarantee",
        xlabel="physical sites",
        ylabel="sufficient time for error ≤ 0.0001",
    )
    grid = sorted(
        (
            row
            for row in csvrows("moment_grid.csv")
            if int(row["n"]) == 4096 and float(row["t"]) <= 2.5
        ),
        key=lambda row: float(row["t"]),
    )
    ax[2].semilogy(
        [float(row["t"]) for row in grid],
        [float(row["upper"]) for row in grid],
        "o-",
        color="#30618a",
        label="polynomial upper",
    )
    separated = [row for row in grid if float(row["stationary_lower"]) > 0]
    ax[2].semilogy(
        [float(row["t"]) for row in separated],
        [float(row["stationary_lower"]) for row in separated],
        "^--",
        color="#b16733",
        label="stationary lower",
    )
    archives = [
        row
        for row in csvrows("moment_paths.csv")
        if int(row["n"]) == 4096
        and "adaptive" in row["file"]
        and float(Fraction(row["time"])) <= 2.5
    ]
    ax[2].semilogy(
        [float(Fraction(row["time"])) for row in archives],
        [float(row["signed_upper"]) for row in archives],
        "s",
        fillstyle="none",
        ms=9,
        color="#242424",
        label="stored MPO upper",
    )
    ax[2].axhline(0.0001, color="#777", ls=":", label="target 0.0001")
    ax[2].set(
        title="S120 at 4,096 sites",
        xlabel="physical time",
        ylabel="signed-root distance bound",
    )
    for a in ax:
        a.grid(alpha=0.2)
        a.legend(fontsize=8)
    fig.savefig(OUT / "coherent_scaling.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
