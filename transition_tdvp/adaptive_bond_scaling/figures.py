"""Vector plot bodies. ReportLab supplies headings, annotation and folios."""

import csv
import gzip
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from .design import DATA, SIZES, read, ref

INK = "#163249"
GREEN = "#007870"
BLUE = "#3959AB"
GOLD = "#bd610d"
MAG = "#a43862"
GREY = "#637589"
plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd5dc",
        "axes.titleweight": "bold",
        "axes.titlepad": 11,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "lines.linewidth": 1.9,
        "lines.markersize": 5,
    }
)


def records(file):
    with (gzip.open if file.endswith(".gz") else open)(DATA / file, "rt") as f:
        return list(csv.DictReader(f))


summary = {(x["case"], int(x["D"]), x["policy"]): x for x in records("summary.csv")}
traces = defaultdict(list)
for x in records("events.csv.gz"):
    if x["rep"] == "1" and x["status"] not in ("stop", "ungraded") and int(x["event"]) >= 0:
        traces[x["case"], int(x["D"]), x["policy"]].append(x)
keys = ["bweak", "bhalf", "dweak", "dhalf"]
titles = ["V = 0   /   weak", "V = 0   /   strong", "V = 0.5   /   weak", "V = 0.5   /   strong"]


def panel(r, c, **kw):
    fig, axs = plt.subplots(r, c, figsize=(13.5, 9), squeeze=False)
    opts = dict(left=0.088, right=0.969, bottom=0.147, top=0.746, wspace=0.28, hspace=0.42)
    fig.subplots_adjust(**{**opts, **kw})
    for a in axs.flat:
        a.grid(axis="y", color="#e2e9ef", lw=0.75)
        a.tick_params(length=2, labelsize=9)
    return fig, axs


def legend(fig, items):
    fig.legend(
        [Line2D([], [], color=c, linestyle=s, marker=m, lw=2) for _, c, s, m in items],
        [t for t, *_ in items],
        loc="upper center",
        bbox_to_anchor=(0.52, 0.842),
        ncol=len(items),
        columnspacing=1.8,
    )


def finish(pdf, f):
    pdf.savefig(f, transparent=True)
    plt.close(f)


def support(pdf):
    fig, ax = panel(1, 2, wspace=0.21, bottom=0.18, top=0.72)
    a, b = ax[0]
    d = records("dimer.csv")
    for label, color, style in [
        ("1pct", BLUE, "-"),
        ("0.3pct", GREEN, "-"),
        ("0.1pct", GOLD, "-"),
        ("D5", MAG, "--"),
    ]:
        maxima = defaultdict(int)
        for x in d:
            if x["goal"] == label and float(x["p"]) == 0.5:
                maxima[int(x["n"])] = max(maxima[int(x["n"])], int(x["w_max"]))
        a.plot(
            list(maxima),
            list(maxima.values()),
            style + "o",
            color=color,
            label={"1pct": "1%", "D5": "1% / M at D = 5"}.get(label, label.replace("pct", "%")),
        )
    a.set_xscale("log")
    a.set_xticks([9, 11, 15, 19, 31, 47, 63, 99], [9, 11, 15, 19, 31, 47, 63, 99])
    a.minorticks_off()
    a.set(
        yticks=[3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23],
        ylim=(2, 24),
        xlabel="Chain length N",
        ylabel="Worst minimum width (sites)",
    )
    a.legend(loc="upper left", fontsize=9)
    a.set_title("First sweep   /   strong bath, V = 0", loc="left")
    b.set_title("Strong bath   /   1% per map", loc="left")
    layers = records("windows_layer.csv.gz")
    for k, c, m in [
        ("9bhalf", GREEN, "o"),
        ("9dhalf", BLUE, "s"),
        ("11bhalf", GOLD, "o"),
        ("11dhalf", MAG, "s"),
    ]:
        q = [
            x for x in layers if x["case"] == k and x["region"] == "all" and x["criterion"] == "1%"
        ]
        q.sort(key=lambda x: int(x["layer"]))
        b.plot(
            [int(x["layer"]) for x in q],
            [int(x["w_hi"]) for x in q],
            marker=m,
            color=c,
            linestyle="--" if m == "s" else "-",
            markerfacecolor="white" if m == "s" else c,
            label="N = " + q[0]["n"] + "    V = " + q[0]["v"],
        )
    b.set(
        xticks=[1, 3, 5, 7, 10, 15, 20],
        ylim=(2, 12),
        yticks=[3, 5, 7, 9, 11],
        xlabel="Bath sweep",
        ylabel="Worst minimum width (sites)",
    )
    b.legend(fontsize=9)
    finish(pdf, fig)


def cost(pdf):
    fig, ax = panel(2, 4, hspace=0.27, wspace=0.22)
    for j, k in enumerate(keys):
        ns = list(SIZES) if j < 2 else [9, 11, 13]
        for i, y in enumerate(["cpu", "rss"]):
            a = ax[i, j]
            if not i:
                a.set_title(titles[j])
            for method, c, f in [("tail1500", GREEN, -0.09), ("published", BLUE, 0.09)]:
                for h, n in enumerate(ns):
                    x = summary.get((str(n) + k, 5, method))
                    if not x:
                        continue
                    passed = x["passed"] == "True"
                    val = float(x[y])
                    a.plot(
                        h + f,
                        val,
                        marker="o" if passed else ("x" if x["reason"] == "miss" else "^"),
                        color=c,
                        mfc=c if passed else "white",
                        mew=1.45,
                        ms=5.5,
                    )
                    if passed and int(x["passes"]) > 1:
                        a.vlines(h + f, float(x[y + "_min"]), float(x[y + "_max"]), lw=1, color=c)
            a.set_yscale("log")
            a.set_ylim(*((0.035, 900) if i == 0 else (40, 3200)))
            a.set_xticks(range(len(ns)), ns if i else [])
            a.tick_params(axis="x", labelsize=8)
            a.set_xlim(-0.55, len(ns) - 0.45)
            if i:
                a.set_xlabel("N")
            if not j:
                a.set_ylabel("CPU seconds" if not i else "Peak RSS (MiB)")
            else:
                a.tick_params(labelleft=False)
            a.set_yticks([0.1, 1, 10, 100] if i == 0 else [50, 100, 250, 500, 1000, 2000])
            a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            a.minorticks_off()
    legend(
        fig,
        [
            ("Lift  /  0.0015", GREEN, "", "o"),
            ("S-II-P  /  published", BLUE, "", "o"),
            ("Pass", GREY, "", "o"),
            ("Miss", GREY, "", "x"),
            ("Stopped or ungraded", GREY, "", "^"),
        ],
    )
    finish(pdf, fig)


def timeline(pdf, uniform=False):
    fig, ax = panel(3, 2 if uniform else 4, hspace=0.31, wspace=0.18, top=0.74, bottom=0.155)
    D = 75 if uniform else 5
    for j, k in enumerate(["buniform", "duniform"] if uniform else keys):
        case = "9" + k
        rows = read(ref(case))["rows"][: D * 5 - 1]
        a, b, c = ax[:, j]
        a.set_title(("V = 0" if not j else "V = 0.5") if uniform else titles[j])
        bath = [x for x in rows if x["op"] == "bath"]
        kick = [x["event"] for x in rows if x["op"] == "kick"]
        for p in (a, b, c):
            p.set_xlim(0, D * 5)
            p.set_xticks([0, 75, 150, 225, 300, 374] if uniform else [0, 5, 10, 15, 20, 24])
            if p != c:
                p.tick_params(labelbottom=False)
            for i in kick:
                p.axvline(
                    i,
                    color="#f5ebdf" if uniform else "#e7d7be",
                    lw=0.44 if uniform else 1,
                    zorder=0,
                )
        for w, col, mark in [(4, GOLD, "o"), (6, MAG, "x")]:
            a.plot(
                [x["event"] for x in bath],
                [max(x[f"L{w}"], 1e-9) for x in bath],
                ls="none",
                marker=mark,
                ms=2.8 if uniform else 4,
                color=col,
            )
        a.set_yscale("log")
        a.set_ylim(4e-10, 2e-4 if uniform else 1)
        a.set_yticks([1e-9, 1e-7, 1e-5] if uniform else [1e-9, 1e-5, 1e-1])
        if uniform:
            a.axhline(1e-4, color=GREY, ls="--", lw=1)
            b.set_ylim(0, 1.7)
        else:
            b.set_yscale("log")
            b.set_ylim(0.0001, 170)
            b.set_yticks([0.001, 0.1, 10])
        if "half" not in k:
            b.plot(
                [0] + [x["event"] for x in rows],
                [0] + [100 * x["omitted"] for x in rows],
                color=GREY,
                ls="--",
                lw=2,
            )
        b.axhline(1, color="#1d2832", ls=":", lw=1.1)
        for key, col in [("tail1500", GREEN), ("published", BLUE)]:
            q = traces[case, D, key]
            if not q:
                continue
            t = [float(x["event"]) for x in q]
            for axis, y in [
                (b, [100 * float(x["upper"]) for x in q]),
                (c, [int(x["bond"]) for x in q]),
            ]:
                axis.plot(t, y, color=col, lw=1.6)
                if t[-1] < len(rows):
                    axis.plot(t[-1], y[-1], marker="|", ms=12, mew=2, color=col)
            bad = next((x for x in q if x["status"] == "miss"), None)
            if bad:
                b.plot(
                    int(bad["event"]), 100 * float(bad["upper"]), marker="x", color=col, mew=2, ms=7
                )
        c.set_yscale("log", base=2)
        c.set_ylim(1.7, 380)
        c.set_yticks([4, 16, 64, 256])
        c.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        c.set_xlabel("Event index")
        for axis, lab in zip((a, b, c), ("Loss (nats)", "Root error (%)", "Stored bond")):
            if j == 0:
                axis.set_ylabel(lab)
            else:
                axis.tick_params(labelleft=False)
    legend(
        fig,
        [
            ("4 sites", GOLD, "", "o"),
            ("6 sites", MAG, "", "x"),
            ("Lift", GREEN, "-", None),
            ("S-II-P", BLUE, "-", None),
            ("Bath omitted  /  weak", GREY, "--", None),
            ("Kick", "#bd9e72", "", "|"),
            ("First miss", INK, "", "x"),
        ],
    )
    finish(pdf, fig)


def endpoint(pdf):
    fig, ax = panel(2, 2, hspace=0.32, wspace=0.19)
    for j, letter in enumerate("bd"):
        a, b = ax[:, j]
        a.set_title("V = 0" if not j else "V = 0.5")
        for s, style, col in [("merged", "-", GOLD), ("split", "--", MAG)]:
            case = "9" + letter + s
            q = read(ref(case))["rows"]
            step = 1 if s == "merged" else 16
            bath = [r for r in q if r["op"] == "bath"]
            groups = [bath[i : i + step] for i in range(0, len(bath), step)]
            peak = [max(1.0e-9, max(max(r["L4"], r["L6"]) for r in g)) for g in groups]
            a.plot(range(1, 21), peak, color=col, ls=style, lw=1.6, marker="o", ms=4)
            if s == "merged":
                b.plot(range(1, 21), [100 * g[-1]["omitted"] for g in groups], ls=":", color=GREY)
            for key, c in [("tail1500", GREEN), ("published", BLUE)]:
                t = traces[case, 5, key]
                yy = [
                    100 * float(r["upper"])
                    for r in t
                    if r["op"] == "bath" and int(r["k"]) % step == 0
                ]
                b.plot(
                    range(1, len(yy) + 1),
                    yy,
                    color=c,
                    ls=style,
                    marker="o" if step == 1 else "s",
                    ms=3.6,
                    mfc=c if step == 1 else "white",
                )
                if yy and len(yy) < 20:
                    b.plot(len(yy), yy[-1], marker="|", ms=11, mew=2, color=c)
        a.axhline(1e-4, color=INK, ls=":", lw=1)
        b.axhline(1, color=INK, ls=":", lw=1)
        a.set_yscale("log")
        a.set_ylim(4e-10, 0.002)
        b.set_ylim(0, 2.05)
        for p in (a, b):
            for k in range(4, 20, 4):
                p.axvline(k + 0.5, lw=1, color="#d8c59e", zorder=0)
            p.set_xlim(0.6, 20.4)
            p.set_xticks([1, 4, 8, 12, 16, 20])
        a.tick_params(labelbottom=False)
        b.set_xlabel("Completed bath group")
        if not j:
            a.set_ylabel("Largest step loss (nats)")
            b.set_ylabel("Endpoint error (%)")
    legend(
        fig,
        [
            ("Merged", GOLD, "-", "o"),
            ("Split", MAG, "--", "o"),
            ("Lift", GREEN, "-", None),
            ("S-II-P", BLUE, "-", None),
            ("Bath omitted", GREY, ":", None),
        ],
    )
    finish(pdf, fig)


if __name__ == "__main__":
    with PdfPages(sys.argv[1]) as pdf:
        support(pdf)
        cost(pdf)
        timeline(pdf)
        timeline(pdf, True)
        endpoint(pdf)
