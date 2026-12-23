"""Cross-method figures from independently checked tables."""

import numpy as np
import matplotlib.pyplot as plt
from .audit import read, index, HERE
from .model import TC
from .study import save

INK = "#153047"
TEAL = "#007c78"
GOLD = "#c54b18"
BLUE = "#4765ac"
NEUTRAL = "#687986"
plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#819196",
        "xtick.color": INK,
        "ytick.color": INK,
        "font.size": 10,
        "legend.frameon": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 11,
        "axes.titlesize": 12,
        "pdf.fonttype": 42,
    }
)


def export(fig, name):
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            out / (name + "." + ext),
            dpi=200,
            bbox_inches="tight",
            metadata=dict(CreationDate=None) if ext == "pdf" else {},
        )
    plt.close(fig)


def decorate(ax, error=True):
    ax.grid(axis="y", color="#dfe5e8", lw=0.8)
    ax.set_axisbelow(True)
    if error:
        ax.axhline(0.01, lw=1.3, ls="--", color=NEUTRAL)
        ax.set_yscale("log")


def bridge():
    rows = read("bridge_data/probes")
    ws = read("bridge_data/windows")
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.55))
    fig.subplots_adjust(wspace=0.34)
    ax, b, c = axs
    for a in axs:
        decorate(a)
    for h in (0, 1):
        col = [GOLD, TEAL][h]
        q = [
            r
            for r in rows
            if r["trial"] == 0
            and r["n"] == 5
            and r["phase"] == "B"
            and r["V"] == 0.5
            and r["mode"] == "isolated"
            and r.get("halo") == h
            and r["width"] == 4
            and r["t"] > 0
        ]
        ax.scatter(
            [r["loss"] for r in q],
            [r["error"] for r in q],
            marker=["o", "s"][h],
            label=["Fit 4", "Fit 6"][h],
            color=col,
            facecolors="none" if h else col,
            s=40,
            zorder=3,
        )
    q = [
        r
        for r in ws
        if r["phase"] == "B" and r["n"] == 5 and r["V"] == 0.5 and r["width"] == 4 and r["t"] > 0
    ]
    q.sort(key=lambda r: r["loss"])
    ax.plot([r["loss"] for r in q], [r["optimum"] for r in q], color=INK, label="Optimum", lw=1.4)
    ax.set_xscale("log")
    ax.set_title("a   Same four-site bridge")
    ax.set_ylabel("Signed root error")
    ax.set_xlabel("CMI loss (nats)")
    ax.set_ylim(0.005, 0.8)
    ax.legend(loc="upper left", fontsize=9)
    for t, col, label in [(0.001, TEAL, "Early"), (TC, GOLD, "Crossing")]:
        u = [r for r in ws if r["phase"] == "B" and r["n"] == 5 and r["V"] == 0.5 and r["t"] == t]
        b.plot(
            [r["width"] for r in u], [r["optimum"] for r in u], "-o", lw=1.8, color=col, label=label
        )
        for w in [4, 6]:
            y = next(
                r["error"]
                for r in rows
                if r["phase"] == "B"
                and r["n"] == 5
                and r["V"] == 0.5
                and r["t"] == t
                and r["width"] == w
                and r.get("halo") == 1
                and r["mode"] == "isolated"
            )
            b.scatter(w, y, marker="s", edgecolors=INK, facecolors="none", s=92, zorder=3)
    b.scatter([], [], marker="s", facecolors="none", edgecolors=INK, s=60, label="Fit with halo")
    b.set(xticks=[4, 6, 8], xlim=(3.6, 8.5), ylim=(2.0e-5, 1.0), xlabel="Active sites")
    b.set_title("b   Wider gates, five per half")
    b.legend(fontsize=9, loc="center right")
    exp = read("bridge_data/exposures")
    for t, col, label in [(0.001, TEAL, "Early"), (TC, GOLD, "Crossing")]:
        q = [
            r
            for r in exp
            if r["phase"] == "B"
            and r["n"] == 7
            and r["V"] == 0.5
            and r["t"] == t
            and r["h"] == 0.001
            and r["trial"] == 0
            and r["mode"] == "own"
        ]
        c.plot([r["u"] for r in q], [r["error"] for r in q], "-o", ms=4, color=col, label=label)
    c.set_ylim(0.0005, 0.02)
    c.set_xlabel("Bridge exposure")
    c.set_title("c   S-II-P, seven per half")
    c.legend(loc="upper right", fontsize=9, ncol=2)
    export(fig, "bridge")


def costs():
    timed = index(read("siip_data/alternating"), "n", "V", "method")
    siip = read("siip_data/aggregate")
    lifts = [r for r in read("lift_data/summary") if r["phase"] == "both" and r["n"] <= 9]
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 3.55))
    fig.subplots_adjust(wspace=0.33)
    a, b, c = axs
    stats = []
    for ax, v in [(a, 0.0), (b, 0.5)]:
        decorate(ax, False)
        for method, color, marker in [("polar", GOLD, "s"), ("spins", TEAL, "o")]:
            values = []
            for n in (5, 7, 9):
                q = timed[n, v, method]
                if n == 9:
                    cost = (
                        next(x["med_s"] for x in lifts if x["group"] == "nine" and x["V"] == v)
                        if method == "polar"
                        else next(x["time"] for x in siip if x["n"] == 9 and x["V"] == v)
                    )
                    q = [dict(total=cost)]
                z = [x["total"] for x in q]
                med = np.median(z)
                values.append(med)
                stats.append(
                    dict(method=method, n=n, V=v, median=med, low=min(z), high=max(z), runs=len(z))
                )
                ax.vlines(n, min(z), max(z), color=color, lw=2)
            ax.plot(
                [5, 7, 9],
                values,
                marker=marker,
                c=color,
                lw=1.8,
                label="Full-width lift" if method == "polar" else "S-II-P",
            )
        ax.set(
            xlabel="Physical spins",
            xticks=[5, 7, 9],
            ylim=(0.07, 560),
            yscale="log",
            xlim=(4.6, 9.35),
        )
        ax.legend(loc="upper left", fontsize=9)
        ax.set_title("a   Uncoupled" if v == 0 else "b   Interacting")
    a.set_ylabel("A + all B endpoints (seconds)")
    decorate(c)
    for method, color, marker in [("polar", GOLD, "s"), ("spins", TEAL, "o")]:
        if method == "polar":
            points = [
                (x["med_s"], x["peak"])
                for x in lifts
                if x["n"] == 7 and x["V"] == 0.5 and x["group"] != "scale"
            ]
        else:
            g = index([x for x in siip if x["n"] == 7 and x["V"] == 0.5], "method")
            points = [
                (np.median([r["time"] for r in series]), series[0]["peak"]) for series in g.values()
            ]
        points.sort()
        c.scatter(*zip(*points), marker=marker, color=color, s=30, alpha=0.85)
        frontier = [
            x for i, x in enumerate(points) if not i or x[1] < min(y[1] for y in points[:i])
        ]
        c.plot(*zip(*frontier), color=color, lw=1.1, alpha=0.85)
    c.set(xlabel="Scan time (seconds)", xscale="log", ylim=(0.001, 1.5))
    c.set_title("c   Seven sites, interacting")
    c.text(0.04, 0.22, "1% target", transform=c.transAxes, fontsize=9, color=NEUTRAL)
    c.set_ylabel("Peak signed error")
    save("cost", stats)
    export(fig, "cost")


def through_time():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.55))
    fig.subplots_adjust(wspace=0.23)
    for ax, phase in [(a, "A"), (b, "B")]:
        decorate(ax)
        for source, name, col in [
            ("siip_data/primary", "S-II-P", TEAL),
            ("lift_data/refine", "Full-width lift", GOLD),
            ("lift_data/primary", "Width 4, fit 6", BLUE),
        ]:
            g = [
                x
                for x in read(source + "_endpoints")
                if x["n"] == 7
                and x["V"] == 0.5
                and x["phase"] == phase
                and x["trial"] == 0
                and x["t"] > 0
                and (name != "Width 4, fit 6" or x["w"] == 4)
            ]
            if phase == "B":
                g = [
                    dict(
                        t=t,
                        error=max(
                            s["error"]
                            if "prefix_peak" not in s
                            else max(s["error"], s["prefix_peak"])
                            for s in seq
                        ),
                    )
                    for (t,), seq in index(g, "t").items()
                ]
            ax.plot(
                [x["t"] for x in g],
                [x["error"] for x in g],
                "-o",
                ms=3.4,
                color=col,
                label=name,
                lw=1.6,
            )
        ax.set(xlabel="Physical time", ylim=(1.0e-9, 1.4), xlim=(-0.02, 1.23))
        if phase == "B":
            ax.axvline(TC, color=NEUTRAL, ls=":", lw=1.3)
            ax.text(TC + 0.025, 3.0e-9, "Half-mix", fontsize=9, color=NEUTRAL)
        ax.set_title(
            "a   A   Accepted spin endpoints"
            if phase == "A"
            else "b   B   Worst bath substep at each time"
        )
    a.legend(loc="lower right", fontsize=9)
    a.set_ylabel("Signed root error")
    export(fig, "through_time")


if __name__ == "__main__":
    bridge()
    costs()
    through_time()
