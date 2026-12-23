"""Physical-clock trajectories on two previously passing spin examples."""

import gzip
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for ax, case, title in zip(
        axes,
        ("scale_12", "scale_14"),
        ("Fair preparation, 10 spins", "Dephased polarized quench, 10 spins"),
    ):
        for arm, label, color, style in [
            ("old", "Original 4/6", "#cc7722", "-"),
            ("new", "First adaptive", "#a43254", "-"),
            ("revised", "Revised adaptive", "#007c70", "--"),
            ("ranked", "Ranked S-II-P", "#344e87", "-"),
        ]:
            with gzip.open(HERE / "data" / arm / (case + ".json.gz")) as f:
                r = json.load(f)
            rows = r["rows"] if arm == "ranked" else r["check"]
            clock = [x for x in rows if x["t"] <= 1.5 and x.get("checkpoint", 1)]
            x = [z["t"] for z in clock]
            y = [100 * z["upper"] for z in clock]
            ax.plot(
                x,
                y,
                style,
                label=label,
                color=color,
                lw=2,
                marker="o" if arm == "old" else None,
                markerfacecolor="none",
                markersize=4,
            )
        ax.axhline(1.0, color="#44474d", lw=1, ls=":")
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Physical time")
        ax.set_ylim(0, 1.72)
        ax.set_xlim(0, 1 if case == "scale_12" else 1.5)
        ax.set_yticks([0, 0.5, 1.0, 1.5])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(visible=True, axis="y", alpha=0.2)
    axes[0].set_ylabel("Guarded error at common clocks (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.23, top=0.89, wspace=0.19)
    fig.savefig(HERE / "dephasing.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
