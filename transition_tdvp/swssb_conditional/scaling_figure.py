"""Plot the independently scored transient and the large-chain lower witnesses."""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

from .scaling_observer import OUT


def read(name):
    return json.loads((OUT / name).read_text())


def draw():
    fig, (trajectory, sizes) = plt.subplots(
        1, 2, figsize=(10.9, 4.0), layout="constrained"
    )
    ref = "cond-p32a0.05uniformc96h0.03125"
    profiles = [
        ("cond-n32a0.05uniformb3c16h0.25", ref, "(3,3) lift, bond 16", "#8b5f25", "o"),
        (
            "cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25",
            "cond-p32a0.05uniformc72h0.015625all",
            "Staged lift, bond 32→48",
            "#1e5982",
            "D",
        ),
        (
            "conditional-ring-siip32-a005-c32",
            ref,
            "S-II-P, bond 32",
            "#8156a2",
            "^",
        ),
    ]
    for name, p, label, color, mark in profiles:
        data = read(f"scaling_score_{name}_{p}.json")["rows"]
        if "staged" in name:
            extra = (
                OUT
                / f"scaling_score_{name}-t12_cond-p32a0.05uniformc72h0.015625-t12.json"
            )
            if extra.exists():
                data.extend(r for r in read(extra.name)["rows"] if r["t"] > 8)
        rows = [r for r in data if r["t"] >= 0.125]
        t = [r["t"] for r in rows]
        y = [r["estimate"] for r in rows]
        trajectory.fill_between(
            t,
            [r["two_se_lower"] for r in rows],
            [r["two_se_upper"] for r in rows],
            alpha=0.16,
            color=color,
            linewidth=0,
        )
        marks = [
            i for i, time in enumerate(t) if time in (0.125, 0.5, 1, 2, 4, 8, 10, 12)
        ]
        trajectory.plot(
            t, y, marker=mark, markevery=marks, lw=1.6, label=label, color=color, ms=4
        )
    for y in (0.001, 0.01):
        trajectory.axhline(y, color="#696969", lw=0.8, ls="--", zorder=0)
    trajectory.set(
        xscale="log",
        yscale="log",
        ylabel="Global signed-root error (estimate)",
        xlabel="Physical time",
        title="A   Absorbing uniform ring, 32 sites",
    )
    trajectory.set_xticks(
        [0.125, 0.5, 1, 2, 4, 8, 12], [".125", ".5", "1", "2", "4", "8", "12"]
    )
    trajectory.legend(frameon=False, fontsize=8, loc="lower right")
    ns = np.array([32, 64, 128, 256])
    for a, T, label, color, marker in (
        (0.05, 32, "Absorbing, zero buffer", "#8b5f25", "o"),
        (0.8, 8, "Active, zero buffer", "#197793", "s"),
    ):
        series = []
        for n in ns:
            data = read(f"scaling_n{n}_a{a:g}_uniform_b0_c4_h0.5_t{T}.json")["rows"]
            series.append(max(r["count_lcb"] or 0 for r in data if r["t"] <= 8))
        sizes.plot(ns, series, color=color, marker=marker, label=label, lw=1.5, ms=5)
    block = []
    for n in ns[1:]:
        name = (
            f"scaling_blocks_cond-n{n}a0.05uniformb2c12h0.25"
            + ("_m262144" if n == 256 else "")
            + ".json"
        )
        block.append(read(name)["peak_lower"])
    sizes.plot(
        ns[1:],
        block,
        marker="D",
        color="#08755c",
        label="Absorbing, radius two",
        ms=4.5,
    )
    sizes.axhline(0.01, color="#696969", ls="--", lw=0.8)
    sizes.set(
        xscale="log",
        yscale="log",
        xlabel="Physical sites",
        ylabel="Lower bound on peak signed error",
        title="B   Whole-chain witnesses through time 8",
        ylim=(0.007, 0.8),
    )
    sizes.set_xticks(ns, [str(n) for n in ns])
    sizes.legend(frameon=False, fontsize=8)
    for ax in (trajectory, sizes):
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=".89", ls=":", zorder=0)
    path = Path(__file__).with_name("scaling.png")
    fig.savefig(path, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    draw()
