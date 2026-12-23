"""Vector panels. Figures use the archived physical trajectories and joined records only."""

import json, os, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from .common import HERE
from .tables import tab, observer, primary

out = Path(os.environ.get("PLOT_OUT", HERE / "figures"))
ink = "#162F45"
navy = "#235591"
rust = "#C14A12"
green = "#007867"
plum = "#863B91"
grey = "#718392"
red = "#BD283E"
colors = {"L": rust, "W": green, "R": plum, "S": navy}
cases = ["00", "10", "01", "11"]
names = {"A": "A   /   Single-site flips", "B": "B   /   Alternating coherent pairs"}
params = {"A": "p = 1/4", "B": "p = 1/4, theta = pi/12"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.labelsize": 10.3,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#A6BBC5",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "lines.solid_capstyle": "round",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.axisbelow": True,
    }
)


def item(c, label, ls="-", mk=None, open=False):
    return Line2D(
        [], [], color=c, ls=ls, lw=1.65, marker=mk, ms=5.2, mfc="white" if open else c, label=label
    )


def canvas(rows, handles):
    fig, ax = plt.subplots(rows, 4, figsize=(13.5, 8.7))
    fig.subplots_adjust(
        left=0.088,
        right=0.976,
        bottom=0.151,
        top=0.794,
        hspace=0.22 if rows == 2 else 0.24,
        wspace=0.23,
    )
    for j, c in enumerate(cases):
        ax[0, j].set_title(f"J = {0.5 * int(c[0]):g}     η = {0.9 * int(c[1]):g}", pad=9)
        for k in range(rows):
            a = ax[k, j]
            a.grid(axis="y", color="#DDE6EB", lw=0.55)
            a.set_yscale("log")
            a.tick_params(labelleft=not j, labelbottom=k == rows - 1)
            a.minorticks_off()
    f = fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="center",
        bbox_to_anchor=(0.52, 0.879),
        fontsize=9.2,
        frameon=False,
        columnspacing=1.5,
        handlelength=2.25,
        handletextpad=0.5,
    )
    fig.canvas.draw()
    assert f.get_window_extent().width < fig.bbox.width * 0.97
    return fig, ax


def scale(ax, lo, hi, ticks, label):
    for a in ax:
        a.set_ylim(lo, hi)
        a.set_yticks(ticks)
        a.set_yticklabels(
            [f"{v:g}" if v >= 0.001 else r"$10^{%d}$" % int(np.log10(v)) for v in ticks]
        )
    ax[0].set_ylabel(label, labelpad=6)


def error(ax):
    scale(ax, 1e-4, 140, [0.001, 0.01, 0.1, 1, 10, 100], "Peak root error (%)")
    for a in ax:
        a.axhline(1, ls="--", lw=1, color=red, zorder=1)


def losses(ax):
    scale(ax, 6e-11, 1.35, [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1], "CMI loss (nats)")
    for a in ax:
        a.axhspan(6e-11, 1e-4, color="#E9F6F1", zorder=0)
        a.axhspan(0.1, 1.35, color="#FDECE6", zorder=0)
        for v in (1e-4, 0.1):
            a.axhline(v, color=grey, lw=0.7, ls="--")


def labels(m, r=False):
    return (
        [
            item(rust, "Lift 3" if m == "A" else "Lift 4"),
            item(green, "Lift 5" if m == "A" else "Lift 5 left"),
        ]
        + ([item(plum, "Lift 5 right", "--")] if r else [])
        + [item(navy, "S-II-P")]
    )


def support(m, scan, emit):
    n = 10
    a = 1 if m == "A" else 2
    col = [rust, navy, green]
    fig, axes = canvas(
        2,
        [item(c, f"Layer {d}", "-", "o") for d, c in zip((1, 6, 20), col)]
        + [
            item(grey, "All placements", "", "."),
            item(ink, "Fitted, before split", "", "^", True),
            item(ink, "After split", "", "x"),
            item(red, "1%", "--"),
        ],
    )
    losses(axes[0])
    error(axes[1])
    axes[1, 0].set_ylabel("Single-map error (%)")
    for j, s in enumerate(cases):
        top, bot = axes[:, j]
        for l, c, shift in zip((1, 6, 20), col, (-0.14, 0, 0.14)):
            groups = defaultdict(list)
            for r in scan:
                if r["case"] == m + str(n) + "-" + s and int(r["m"]) == 1 + (l - 1) * n // a:
                    groups[int(r["width"]) - a].append(r)
            xs = []
            ys = []
            es = []
            for b in sorted(groups):
                rows = groups[b]
                assert len(rows) == b + 1
                q = min(rows, key=lambda r: float(r["optimum"]))
                x = b + shift
                xs.append(x)
                ys.append(max(1e-10, float(q["L"])))
                es.append(max(0.00015, float(q["optimum"]) * 100))
                top.scatter(
                    [x] * len(rows),
                    [max(1e-10, float(r["L"])) for r in rows],
                    s=8,
                    color=c,
                    alpha=0.45,
                    lw=0,
                )
                bot.scatter(
                    [x] * len(rows),
                    [max(0.00015, float(r["optimum"]) * 100) for r in rows],
                    s=8,
                    color=c,
                    alpha=0.45,
                    lw=0,
                )
                for r in rows:
                    if r["pre"]:
                        xx = x + (0.045 if r["before"] > r["after"] else -0.045)
                        bot.plot(
                            xx,
                            max(0.00015, 100 * float(r["pre"])),
                            "^",
                            mfc="none",
                            mec=c,
                            ms=6,
                            mew=0.9,
                            zorder=4,
                        )
                        bot.plot(
                            xx,
                            max(0.00015, 100 * float(r["post"])),
                            "x",
                            c=c,
                            ms=5,
                            mew=1,
                            zorder=4,
                        )
            top.plot(xs, ys, "o-", c=c, ms=3, lw=1.2)
            bot.plot(xs, es, "o-", c=c, ms=3, lw=1.2)
        for axis in (top, bot):
            axis.set_xticks(range(n - a))
            axis.set_xlim(-0.52, n - 1 - a + 0.52)
    fig.text(
        0.53,
        0.092,
        "Physical buffer sites in total   |   window width minus channel width",
        ha="center",
        fontsize=10.4,
    )
    emit(
        fig,
        f"support_{m}",
        names[m] + "    /    How much support does one map require?",
        f"N = 10, {params[m]}. First channel of each indicated layer. Lines pair the best polar error with its own loss. Rightmost points omit one spin.",
        "Shading marks small and large loss. Values below 1e-10 nats or 0.00015% sit at the plotting floor. Fits use exact incoming roots, including both five-site placements for B.",
    )


def trajectory(m, n, events, emit):
    step = n if m == "A" else n // 2
    narrow = "L3" if m == "A" else "L4"
    right = m == "B" and n <= 10
    fig, axes = canvas(
        2,
        [item(ink, "Primary loss"), item(rust, "Narrow loss", ":")]
        + labels(m, right)
        + [
            item(grey, "No bath", "--"),
            item(red, "1%", "--"),
            item(red, "First miss", "", "o", True),
        ],
    )
    losses(axes[0])
    error(axes[1])
    axes[1, 0].set_ylabel("Root error (%)")
    for j, c in enumerate(cases):
        key = m + str(n) + "-" + c
        top, bot = axes[:, j]
        r = observer(key)[0][1:]
        xx = np.arange(1, len(r) + 1) / step
        for a in top, bot:
            for d in range(1, 21):
                mark = d in [1, 6, 10, 20]
                a.axvline(
                    d, lw=0.88 if mark else 0.45, color="#9AB4C1" if mark else "#DBE4E8", zorder=0.5
                )
            a.set_xticks([1, 6, 10, 15, 20])
            a.set_xlim(-0.2, 20.35)
        for field, color, ls in ((narrow, rust, ":"), (primary(key), ink, "-")):
            top.plot(xx, [max(1e-10, x[field]) for x in r], ls, c=color, lw=1.15)
            top.plot(xx[0], max(1e-10, r[0][field]), "o", c=color, ms=3)
        bot.plot(xx, [100 * x["omitted"] for x in r], "--", c=grey, lw=1.05)
        for k in (["R"] if right else []) + ["L", "W", "S"]:
            v = events[key, k]
            x = [int(t["m"]) / step for t in v]
            y = [100 * float(t["upper"]) for t in v]
            if not x:
                continue
            bot.plot(x, y, ls="--" if k == "R" else "-", c=colors[k], lw=1.18)
            if x[-1] < 20:
                bot.plot(x[-1], y[-1], "s", c=colors[k], ms=4, zorder=5)
            miss = next((i for i, t in enumerate(v) if t["point"] == "miss"), None)
            if miss is not None:
                bot.plot(x[miss], y[miss], "o", mfc="none", mec=red, mew=1.1, ms=6.2, zorder=6)
    fig.text(
        0.53,
        0.092,
        "Layer   |   one point per physical channel, darker rules at depths 1, 6, 10 and 20",
        ha="center",
        fontsize=10.4,
    )
    emit(
        fig,
        f"path_{m}{n}",
        names[m] + f"    /    Twenty layers at N = {n}",
        f"{params[m]}. Each layer has {step} channels. Primary loss uses width {5 if m == 'A' else 6}, narrow loss uses {narrow[-1]}. Errors include numerical allowances. Squares mark resource stops.",
        "The green band is at most 1e-4 nat and the red band starts at 0.1 nat. Losses below 1e-10 are clipped for display. Each lift queries two additional sites.",
    )


def scaling(m, d, times, summary, emit):
    fig, axes = canvas(
        3,
        labels(m)
        + [
            item(ink, "Pass", "", "o"),
            item(ink, "Miss", "", "x"),
            item(ink, "Stopped", "", "s", True),
            item(ink, "Ungraded", "", "o", True),
            item(red, "1%", "--"),
        ],
    )
    error(axes[0])
    scale(axes[1], 0.004, 1600, [0.01, 0.1, 1, 10, 100, 1000], "CPU time (s)")
    scale(axes[2], 0.62, 4500, [1, 10, 100, 1000], "Working bond")
    ns = [8, 10, 12, 16, 24, 32]
    for j, c in enumerate(cases):
        for a in axes[:, j]:
            a.set_xticks(range(len(ns)), ns)
            a.set_xlim(-0.47, 5.46)
            a.axvspan(-0.47, 1.44, color="#EDF4F8", zorder=0)
        for k, delta in zip("LWS", (-0.16, 0, 0.16)):
            color = colors[k]
            for i in range(3):
                a = axes[i, j]
                x = []
                y = []
                prev = None
                for ix, n in enumerate(ns):
                    key = (m + str(n) + "-" + c, k, str(d))
                    if key not in times:
                        continue
                    row = times[key]
                    status = row["status"]
                    b = summary[key]
                    if i == 0:
                        if int(b["graded"]) == 0:
                            continue
                        z = 100 * float(row["peak"])
                    else:
                        z = float(row["cpu" if i == 1 else "work"])
                    q = ix + delta
                    if (
                        x
                        and q - x[-1] < 1.01
                        and status in ("miss", "pass")
                        and prev in ("miss", "pass")
                    ):
                        a.plot([x[-1], q], [y[-1], z], color=color, lw=1.05, alpha=0.86)
                    x.append(q)
                    y.append(z)
                    prev = status
                    marker = dict(
                        pass_="o", miss="x", stopped="s", ungraded="o", uncertain="D"
                    ).get(status, "o")
                    a.plot(
                        q,
                        z,
                        marker=marker,
                        ls="none",
                        ms=5,
                        mew=1.25,
                        mec=color,
                        mfc=color if status == "pass" else "white",
                        zorder=3,
                    )
    fig.text(
        0.53,
        0.092,
        "Ring size N   |   points offset by method, shaded sizes have full coverage",
        ha="center",
        fontsize=10.4,
    )
    emit(
        fig,
        f"cost_{m}_D{d:02d}",
        names[m] + f"    /    Cost and accuracy at depth {d}",
        f"{params[m]}. CPU time includes routing and failed attempts. Three-trial medians for unbiased N = 8, 10 and one trial elsewhere. Bond includes temporary growth.",
        "Errors cover graded outputs only. Blank means no graded output. A known miss can precede missing grades. Squares show work through a stop, including any earlier miss.",
    )


def focus(events, scan, emit):
    case = "B10-10"
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(13.5, 8.7))
    fig.subplots_adjust(left=0.089, right=0.968, top=0.79, bottom=0.158, wspace=0.23, hspace=0.5)
    handles = labels("B", True)[:3] + [
        item(ink, "Width 6 loss"),
        item(grey, "Uncut replay", "--"),
        item(red, "1%", "--"),
    ]
    fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="center",
        bbox_to_anchor=(0.52, 0.879),
        fontsize=9.6,
        frameon=False,
    )
    a.set_title("N = 8    /    The split changes later fits", loc="left", pad=8)
    b.set_title("N = 10    /    Loss on the actual windows", loc="left", pad=8)
    c.set_title("N = 10    /    Error through the first miss", loc="left", pad=8)
    d.set_title("N = 10    /    Replay of physical map 92", loc="left", pad=8)
    pilot = tab("pilot.csv")
    for ax in [a, c, d]:
        ax.set_ylabel("Root error (%)")
        ax.axhline(1, color=red, lw=1.1, ls="--")
    for ax in a, b, c, d:
        ax.grid(axis="y", lw=0.6, color="#D6E2E8")
    for ax, n in ((a, 80), (b, 100), (c, 100)):
        ax.set_xlabel("Physical map")
        ax.set_xlim(0, n)
        ax.set_xticks([1] + list(range(20, n + 1, 20)))
    b.set_ylabel("CMI loss (nats)")
    b.set_yscale("log")
    b.set_ylim(5e-7, 5e-4)
    b.axhspan(5e-7, 1e-4, color="#E9F6F1")
    b.axhline(1e-4, color=grey, lw=0.8, ls="--")
    b.minorticks_off()
    ref = observer(case)[0][1:]
    b.plot(range(1, 101), [v["L6"] for v in ref], c=ink, lw=1.1)
    c.axvline(92, color=grey, ls=":", lw=1)
    c.set_ylim(0, 1.2)
    d.set_yscale("log")
    d.set_ylim(0.0009, 2.0)
    d.set_yticks([0.001, 0.01, 0.1, 1], ["0.001", "0.01", "0.1", "1"])
    d.set_xticks(
        range(5),
        [
            "Polar\noptimum",
            "Fit before\nsplit",
            "Fit after\nsplit",
            "Path before\nsplit",
            "Path after\nsplit",
        ],
    )
    d.set_xlim(-0.51, 4.51)
    d.axvspan(-0.51, 2.49, color="#EDF4F8")
    d.minorticks_off()
    for i, (k, field, before, w) in enumerate(
        [("L", "L4", 1, 4), ("W", "L5", 2, 5), ("R", "L5r", 1, 5)]
    ):
        col = colors[k]
        rows = [v for v in pilot if v["policy"] == k and int(v["m"]) <= 80]
        for key, ls in (("exact", "--"), ("split_post", "-")):
            a.plot(range(1, 81), [100 * float(v[key]) for v in rows], ls=ls, c=col, lw=1.35)
        b.plot(range(1, 101), [v[field] for v in ref], ls=":" if k == "R" else "-", c=col, lw=1.2)
        v = events[case, k]
        c.plot(range(1, 101), [100 * float(u["raw"]) for u in v], c=col, lw=1.5)
        q = next(
            u
            for u in scan
            if u["case"] == case
            and u["m"] == "92"
            and int(u["before"]) == before
            and int(u["width"]) == w
        )
        pts = [q["optimum"], q["pre"], q["post"], v[91]["pre"], v[91]["raw"]]
        d.scatter(np.arange(5) + 0.11 * (i - 1), np.array(pts, float) * 100, c=col, s=34, zorder=4)
    c.plot(92, 100 * float(events[case, "L"][91]["raw"]), "o", ms=7, mec=red, mfc="none", mew=1.3)
    emit(
        fig,
        "drift_B",
        "B   /   How placement and compression change accumulated error",
        "J = 0.5, eta = 0, p = 1/4, theta = pi/12. Raw distances. The four-site lift first misses at map 92 of 100, already above 1% before that split.",
        "Bottom right, blue shading denotes an exact incoming root. The last two columns use the actual trajectory. Each point is a distance to the target, so the values do not add.",
    )


def main():
    out.mkdir(parents=True, exist_ok=True)
    scan = tab("optima.csv")
    events = defaultdict(list)
    for a in tab("events.csv.gz"):
        if a["rep"] == "1" and int(a["m"]) > 0 and int(a["n"]) <= 12:
            events[a["case"], a["policy"]].append(a)
    times = {(a["case"], a["policy"], a["D"]): a for a in tab("timings.csv")}
    summary = {(a["case"], a["policy"], a["D"]): a for a in tab("summary.csv") if a["rep"] == "1"}
    headers = []
    with PdfPages(out / "panels.pdf", metadata={"CreationDate": None}) as doc:

        def emit(fig, key, title, sub, note):
            doc.savefig(fig)
            print(key, flush=True)
            headers.append([key, title, sub, note])
            plt.close(fig)

        for m in "AB":
            support(m, scan, emit)
        for n in (8, 10, 12):
            if n == 12 and "preview" in sys.argv:
                continue
            for m in "AB":
                trajectory(m, n, events, emit)
        focus(events, scan, emit)
        for d in [20] if "preview" in sys.argv else [1, 6, 10, 20]:
            for m in "AB":
                scaling(m, d, times, summary, emit)
    (out / "headers.json").write_text(json.dumps(headers))


if __name__ == "__main__":
    main()
