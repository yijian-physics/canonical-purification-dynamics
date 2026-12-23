"""Small multiples for the two independent drift measurements."""

import matplotlib.pyplot as plt
import numpy as np
from .spin_audit import read, HERE

INK = "#173042"
ORANGE = "#bb521c"
TEAL = "#00796f"
BLUE = "#405d9f"
GOLD = "#d49322"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bccad2",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
    }
)


def draw():
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.7))
    fig.subplots_adjust(left=0.088, right=0.975, bottom=0.09, top=0.83, hspace=0.55, wspace=0.29)
    a, b, c, d = axes.ravel()
    fig.text(0.03, 0.945, "Where the signed error goes", fontsize=19, weight="bold")
    fig.text(
        0.03,
        0.903,
        "Panels A–C use the same 320 dissipative factors at N = 5, V = 64. Panel D uses six fresh trajectories.",
        fontsize=11,
    )
    for ax in axes.ravel():
        ax.grid(axis="y", alpha=0.23)
        ax.set_axisbelow(True)

    def get(arm):
        return [
            r
            for r in read(0, arm, int(arm in ("combined", "correction")))["sequence"]
            if "continuous" in r
        ]

    def values(seq, k):
        return np.array([r[k] for r in seq])

    arms = ["v2", "correction", "fit", "combined"]
    labels = ["V2", "Correction only", "Fit only", "Combined"]
    colors = [ORANGE, GOLD, BLUE, TEAL]
    for arm, label, col in zip(arms, labels, colors):
        seq = get(arm)
        times = values(seq, "t")
        a.plot(
            times,
            100 * values(seq, "continuous"),
            color=col,
            label=label,
            lw=2 if arm != "correction" else 1.4,
            ls="--" if arm == "correction" else "-",
        )
        if arm in ("fit", "combined"):
            y = values(seq, "uncut") ** 2
            ss = values(seq, "rss_error") ** 2
            b.plot(times, (y - ss) * 1e6, color=col, lw=2, label=label + " · cross")
            b.plot(times, ss * 1e6, color=col, ls="--", label=label + " · sum of squares")
    a.axhline(1, color=INK, ls=":", lw=1)
    a.set(yscale="log", ylabel="Signed distance (%)", xlabel="Physical time", ylim=(0.002, 4))
    a.set_title("A   Continuous target at each step")
    a.legend(loc="lower right", fontsize=8, frameon=False, ncol=2)
    b.set(xlabel="Physical time", ylabel="Squared error × 10⁶")
    b.set_title("B   Frozen gates, no intermediate cuts")
    b.legend(loc="upper left", fontsize=8, frameon=False)
    for arm, col in zip(arms, colors):
        z = get(arm)[-1]
        c.scatter([arm], [z["uncut"] * 100], color=col, s=42)
        c.scatter([arm], [z["rss_error"] * 100], facecolor="white", edgecolor=col, s=42, lw=1.6)
    c.set_yscale("log")
    c.set_xticks(range(4), ["V2", "Correction", "Fit", "Combined"])
    c.set_ylim(0.019, 4.0)
    c.set_ylabel("Final signed distance (%)")
    c.set_title("C   Final error ●   versus root-sum-square ○")
    ls = []
    gs = []
    hs = []
    for i in range(7, 13):

        def peak(arm):
            r = read(i, arm, 1)
            return max(max(k["post"], k.get("continuous", 0)) for k in r["sequence"]) + 2e-6

        z = read(i, "fit", 1)
        ls.append(f"{z['n']} / {z['v']:g}")
        gs.append(100 * (1 - peak("combined") / peak("fit")))
        hs.append(100 * (1 - peak("combined") / peak("instant")))
    loc = np.arange(6)
    d.bar(loc - 0.18, gs, 0.36, color=TEAL, label="Over fit only")
    d.bar(loc + 0.18, hs, 0.36, color=GOLD, label="Over instantaneous correction")
    d.set_xticks(loc, ls, fontsize=9)
    d.set_title("D   Reduction in guarded peak error")
    d.set_xlabel("Sites / interaction V")
    d.set_ylabel("Reduction (%)")
    d.axhline(0, color=INK, lw=0.7)
    d.legend(frameon=False, fontsize=8)
    for ax in (a, b):
        ax.set_xlim(0, 0.2)
        ax.set_xticks(np.arange(0, 0.21, 0.05))
    fig.savefig(HERE / "drift.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw()
