"""Draw vector panels from tables only. Header/footer assembly uses ReportLab."""

import csv, gzip, os, json
from collections import defaultdict
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
from .tables import read_tab, DATA, HERE, read

OUT = Path(os.environ.get("PLOT_OUT", HERE / "figures"))
INK = "#132F43"
L = "#007968"
S = "#9B4184"
GREY = "#657785"
GOLD = "#B45B12"
BLUE = "#3157B4"
RED = "#B03030"
COL = [L, S]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "axes.titlesize": 11.5,
        "axes.titlepad": 9,
        "lines.linewidth": 1.7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#C4D2DA",
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "xtick.major.size": 2,
        "ytick.major.size": 0,
        "axes.formatter.limits": (-3, 4),
        "legend.frameon": False,
        "legend.fontsize": 9.6,
    }
)
all_events = defaultdict(list)
for f in csv.DictReader(gzip.open(DATA / "events.csv.gz", "rt")):
    if f["rep"] == "1":
        all_events[f["source"], f["case"], int(f["D"]), f["method"], f["policy"]].append(f)


def key(a):
    return (a["source"], a["case"], int(a["D"]), a["method"], a["policy"])


summ = {key(a): a for a in read_tab("results.csv") if a["rep"] == "1"}
times = {key(a): a for a in read_tab("timings.csv")}


def job(c, d, m, k="full", src=None):
    spatial = int(c.split("d")[0].split("b")[0]) > 9
    if src is None:
        src = "stream" if spatial else "block"
    if k == "full" and src != "block":
        k = (
            "tail1500"
            if m == "lift"
            else ("short" if c.endswith("weak") and spatial and src == "stream" else "published")
        )
    return (src, c, d, m, k)


def ev(q):
    return [a for a in all_events[q] if int(a["event"]) >= 0]


def vals(x, k):
    return np.asarray([float(a[k]) if a[k] != "" else np.nan for a in x])


def ref(c, d):
    return read(DATA / "refs" / (c + ".json.gz"))["rows"][
        : 5 * d - 1 if c[0] == "9" and "split" not in c else None
    ]


def fig(nr, nc, top=0.796, bot=0.135, ws=0.28, hs=0.36, **kw):
    f, axs = plt.subplots(nr, nc, figsize=(13.5, 8.7), squeeze=False, **kw)
    f.subplots_adjust(left=0.075, right=0.975, top=top, bottom=bot, wspace=ws, hspace=hs)
    for ax in axs.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE6EA", lw=0.7)
    return f, axs


pages = []


def save(f, slug, head, sub, note):
    pdf.savefig(f)
    pages.append([slug, head, sub, note])
    plt.close(f)


def line(name, c, ls="-", mark=None):
    return Line2D([], [], lw=2, color=c, ls=ls, label=name, marker=mark, ms=5)


def legend(f, handles, ncols=None, y=0.889):
    f.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, y),
        ncol=ncols or len(handles),
        columnspacing=1.6,
        handlelength=2.2,
    )


def kicks(ax, rs, long=False):
    x = [i for i, u in enumerate(rs, 1) if u["op"] == "kick"]
    if long:
        ax.plot(
            x,
            [0.015] * len(x),
            ls="",
            marker="|",
            markersize=4,
            transform=ax.get_xaxis_transform(),
            color="#9DABB6",
        )
    else:
        for i in x:
            ax.axvline(i, color="#DBE2E6", lw=2.5, zorder=-5)
    ax.set_xlim(-0.25, len(rs) + 0.25)


def threshold(ax):
    ax.axhline(1, color=RED, ls=(0, (4, 3)), lw=1.15)


def logaxis(ax, b, t):
    ax.set_yscale("log")
    ax.set_ylim(b, t)


def losses(ax, rs, long):
    i = [i for i, r in enumerate(rs, 1) if r["op"] == "bath"]
    for k, color, marker in (("L4", BLUE, "o"), ("L6", GOLD, "+")):
        a = np.maximum([rs[j - 1][k] for j in i], 1e-10)
        ax.plot(
            i, a, color=color, ls="" if long else "-", lw=0.85, marker=marker, ms=3 if long else 4
        )
    logaxis(ax, 4e-11, 2)
    ax.axhline(0.0001, ls="--", color=GREY, lw=1)
    ax.axhline(0.1, ls=":", color=GREY, lw=1)
    ax.set_yticks([1e-10, 1e-7, 1e-4, 0.1])


def curves(ax, bx, q, color, old):
    rows = ev(q)
    if not rows:
        return
    x = vals(rows, "event")
    for panel, key_, factor in [(ax, "upper", 100), (bx, "chi", 1)]:
        if panel is None:
            continue
        y = vals(rows, key_) * factor
        panel.plot(
            x,
            y,
            color=color,
            ls="--" if old else "-",
            lw=1.25 if old else 1.55,
            alpha=0.76 if old else 0.98,
        )
        miss = summ[q]["first"]
        if miss and float(miss) >= 0:
            panel.plot(
                float(miss),
                y[np.where(x == int(miss))[0][0]],
                marker="x",
                color=color,
                ms=8,
                mew=1.7,
            )
        if summ[q]["stop"] != "complete":
            panel.plot(x[-1], y[-1], marker="s", mfc="white", mec=color, ms=5.5)


def trajectories(n, d, kind=None):
    long = d == 75
    cols = 2 if long else 4
    f, a = fig(3, cols, hs=0.24, ws=0.23)
    rlist = [(t, s) for s in ([kind] if long else ["weak", "half"]) for t in "bd"]
    weak = kind == "uniform"
    for ix, (t, s) in enumerate(rlist):
        c = f"{n}{t}{s}"
        rs = ref(c, d)
        for ax in a[:, ix]:
            kicks(ax, rs, long)
        a[0, ix].set_title(
            "V = %s%s"
            % (
                "0" if t == "b" else "0.5",
                "" if long else "    p = " + ("2e-6" if s == "weak" else "0.5"),
            )
        )
        losses(a[0, ix], rs, long)
        threshold(a[1, ix])
        a[1, ix].plot(range(1, len(rs) + 1), 100 * vals(rs, "omitted"), color=GREY, ls="-.", lw=1.4)
        for old in (True, False):
            for m, col in zip(("lift", "siip"), COL):
                source = (("old" if weak else "strongold") if long else "archive") if old else None
                q = job(c, d, m, src=source)
                curves(a[1, ix], a[2, ix], q, col, old)
        logaxis(a[1, ix], 1e-4, 3 if weak else 200)
        logaxis(a[2, ix], 1, 630)
        for r in range(2):
            a[r, ix].tick_params(labelbottom=False)
        a[2, ix].set_xlabel("Event index")
    for i, k in enumerate(["Bath CMI loss (nats)", "Root error (%)", "Stored bond"]):
        a[i, 0].set_ylabel(k)
    legend(
        f,
        [
            line("Width 4", BLUE, "", "o"),
            line("Width 6", GOLD, "", "+"),
            line("Lift", L),
            line("S-II-P", S),
            line("Earlier policy", GREY, "--"),
            line("Baths omitted", GREY, "-."),
            line("1% limit", RED, "--"),
        ],
    )
    if long:
        title = "Cumulative weak dissipation" if weak else "Strong dissipation over 75 sweeps"
        descr = (
            "N = 9     D = 75     p = %s     300 baths and 74 kicks. Each kick has a gray tick. Earlier policies are fresh runs."
            % ("7.5e-6" if weak else "0.5")
        )
    else:
        title = "Four regimes at %d spins" % n
        descr = f"N = {n}     D = 5     {5 * (n // 2)} baths and four kicks. Gray rules mark kicks. Dashed traces use archived runs. "
        if n == 11:
            descr += "The streaming fallback can overlap them."
    save(
        f,
        kind or f"short{n}",
        title,
        descr,
        "Events count baths and kicks after conversion at 0. The bath index counts baths only. Crosses mark first nonpasses, squares mark stops. CMI floor is 1e-10.",
    )


def grouped():
    f, a = fig(3, 2, hs=0.44, ws=0.18)
    marks = [
        ("raw", "Raw", "--"),
        ("end", "Endpoint", ":"),
        ("group", "One iteration", "-."),
        ("full", "Adaptive", "-"),
    ]
    for i, t in enumerate("bd"):
        c = "9" + t + "split"
        gr = [r for r in read_tab("observe_groups.csv") if r["case"] == c]
        rs = [r for r in gr if r["op"] == "bath"]
        x = [j for j, r in enumerate(gr, 1) if r["op"] == "bath"]
        ax = a[0, i]
        ax.set_title("V = " + ("0" if i == 0 else "0.5"))
        for w, col in ((4, BLUE), (6, GOLD)):
            for s, style in (("max", "--"), ("group", "-")):
                ax.plot(
                    x,
                    np.maximum(vals(rs, f"split_{s}_L{w}"), 1e-8),
                    style,
                    color=col,
                    marker="." if s == "group" else None,
                )
        logaxis(ax, 5e-9, 0.002)
        ax.axhline(0.0001, color=GREY, lw=0.85)
        for ax in a[:2, i]:
            kicks(ax, gr)
        a[0, i].tick_params(labelbottom=False)
        ax = a[1, i]
        threshold(ax)
        logaxis(ax, 0.0001, 5)
        ax.plot(range(1, 25), vals(gr, "merged_omitted") * 100, ls="-.", color=GREY)
        for j, m in enumerate(("lift", "siip")):
            timeset = []
            for k, l, style in marks + [("merged", "Merged", "")]:
                q = job(c, 5, m, k) if k != "merged" else job(c.replace("split", "merged"), 5, m)
                rows = [a for a in ev(q) if a["group"]]
                if not rows:
                    continue
                ax.plot(
                    vals(rows, "group"),
                    100 * vals(rows, "upper"),
                    ls=style,
                    marker="o" if not style else None,
                    mfc="none",
                    color=COL[j],
                    ms=4,
                    lw=1.35,
                )
                timeset.append(float(summ[q]["cpu"]))
            if len(timeset) == 5:
                a[2, i].bar(np.arange(5) + (j - 0.5) * 0.34, timeset, 0.33, color=COL[j])
        a[2, i].set_xticks(range(5), ["Raw", "Endpoint", "One iteration", "Adaptive", "Merged"])
        a[2, i].set_ylim(bottom=0)
        ax.set_xlabel("Physical boundary")
    for i, k in enumerate(["CMI loss (nats)", "Root error (%)", "CPU (s)"]):
        a[i, 0].set_ylabel(k)
    legend(
        f,
        [line("Width 4", BLUE), line("Width 6", GOLD), line("Lift", L), line("S-II-P", S)]
        + [line(l, INK, sty) for _, l, sty in marks]
        + [line("Merged", INK, "", "o")],
    )
    save(
        f,
        "groups",
        "Sixteen substeps per physical bath",
        "N = 9     D = 5     P = 1.25e-4     p = 7.813416e-6     Dashed loss is the largest substep. Solid loss is the group sum, matching the merged bath.",
        "Gray rules mark kicks, gray dashes show omission and red marks 1%. Endpoint and merged runs emit 24 outputs. The other paths emit all 324.",
    )


def support():
    head = read_tab("circuit.csv")
    sch = read_tab("circuit_schmidt.csv")
    f, a = fig(2, 3, ws=0.20, hs=0.39)
    for i, n in enumerate((9, 11)):
        for j, u in enumerate((2, 3, 23 if n == 9 else 27)):
            ax = a[i, j]
            ax.set_title(f"N = {n}     event {u}     sweep {1 if j < 2 else 5}")

            def filt(data, incoming="exact"):
                return sorted(
                    [
                        r
                        for r in data
                        if r["case"] == f"{n}dhalf"
                        and int(r["event"]) == u
                        and r["incoming"] == incoming
                        and r["target"] == "oracle"
                        and r["cap"] == "1024"
                        and (r["gate_size"] == "5" if data is sch else r["depth"] == "6")
                    ],
                    key=lambda x: int(x["width"]),
                )

            ax.axvspan(n - 0.18, n + 0.16, color="#F6E6CE")
            threshold(ax)
            for data, k, c, style, mark in [
                (filt(head), "optimum", GREY, "-", "o"),
                (filt(head), "pre", BLUE, "--", "x"),
                (filt(sch), "pre", L, "-", "+"),
                (filt(sch), "post", GOLD, "--", "s"),
                (filt(sch, "baseline"), "post", S, "-", "^"),
            ]:
                if data:
                    ax.plot(
                        vals(data, "width"),
                        np.maximum(100 * vals(data, k), 0.0001),
                        ls=style,
                        c=c,
                        marker=mark,
                        mfc="none",
                        ms=6,
                    )
            logaxis(ax, 4e-5, 200)
            ax.set_xticks(sorted(set(vals(filt(head), "width").astype(int))))
            ax.set_xlim(5.7, n + 0.3)
            if not j:
                ax.set_ylabel("Single-map error (%)")
            if i == 1:
                ax.set_xlabel("Support in spins")
    legend(
        f,
        [
            line("Window optimum", GREY, "-", "o"),
            line("Depth 6", BLUE, "--", "x"),
            line("Schmidt fit", L, "-", "+"),
            line("After compression", GOLD, "--", "s"),
            line("Earlier incoming, compressed", S, "-", "^"),
        ],
    )
    save(
        f,
        "windows",
        "How far can a wider unitary reach?",
        "V = 0.5     D = 5     p = 0.5     Oracle diagnostics with exact targets. Inputs are exact except for the purple curve, which starts from the earlier lift.",
        "Shading marks whole-chain gates. The Schmidt sweep uses five-site gates. Compression cap is 1,024. Errors below 0.0001% appear at the floor. Red marks 1%.",
    )


def ablations():
    f, a = fig(2, 3, ws=0.22, hs=0.43)
    keys = [
        ("full", "Full", L),
        ("memoryless", "No carry", GOLD),
        ("tight", "Tighter, no carry", S),
        ("single", "Single iteration", BLUE),
        ("six", "Width 6", GREY),
        ("local", "Width 8", "#5D7918"),
    ]
    for i, m in enumerate(("lift", "siip")):
        for j, (s, d, p) in enumerate(
            [("weak", 5, "2e-6"), ("uniform", 75, "7.5e-6"), ("half", 5, "0.5")]
        ):
            c = "9d" + s
            ax = a[i, j]
            ax.set_title(f"p = {p}     D = {d}")
            threshold(ax)
            kicks(ax, ref(c, d), d == 75)
            logaxis(ax, 1e-4, 200 if j == 2 else 5)
            for k, l, color in reversed(keys):
                q = job(c, d, m, k)
                z = ev(q)
                if z:
                    xx, yy = vals(z, "event"), 100 * vals(z, "upper")
                    ax.plot(
                        xx,
                        yy,
                        c=color,
                        lw=1.75 if k == "full" else 1.25,
                        ls="-" if k in ("full", "memoryless", "single") else "--",
                    )
                    hit = np.flatnonzero(yy >= 1)
                    if len(hit):
                        ax.plot(xx[hit[0]], yy[hit[0]], "x", c=color)
            if not j:
                ax.set_ylabel(("Lift" if not i else "S-II-P") + " error (%)")
            if i == 1:
                ax.set_xlabel("Event index")
    legend(
        f, [line(l, c, "-" if k in ("full", "memoryless", "single") else "--") for k, l, c in keys]
    )
    save(
        f,
        "ablation",
        "What changes when feedback or fit capacity is removed?",
        "N = 9     V = 0.5     Each panel shows guarded error. Gray marks indicate kicks. Width restrictions apply to the lift only.",
        "No carry drops the propagated defect. Tighter also divides tolerances by four. Single iteration disables retries. Overlapping curves can hide identical outputs.",
    )


def scaling():
    f, a = fig(3, 4, ws=0.31, hs=0.30)
    for j, (t, s) in enumerate([("b", "weak"), ("d", "weak"), ("b", "half"), ("d", "half")]):
        sizes = [9, 11, 13] + ([19, 31, 47, 63] if t == "b" else [])
        title = "V = %s    p = %s" % ("0" if t == "b" else "0.5", "0.5" if s == "half" else "2e-6")
        a[0, j].set_title(title)
        for i, met in enumerate(("cpu", "rss", "peak")):
            ax = a[i, j]
            ax.set_yscale("log")
            for m, color in zip(("lift", "siip"), COL):
                pairs = []
                for x in sizes:
                    q = job(f"{x}{t}{s}", 5, m)
                    if q not in summ:
                        continue
                    z = summ[q]
                    y = float(z[met]) * (100 if met == "peak" else 1)
                    pairs.append((x, y))
                    ok = z["status"] == "pass"
                    mark = "o" if ok else ("x" if z["stop"] == "complete" else "s")
                    ax.plot(
                        x,
                        y,
                        marker=mark,
                        ms=5.3,
                        mec=color,
                        mfc=color if ok else "white",
                        color=color,
                        mew=1.4,
                        zorder=4,
                    )
                    if not ok and z["first"] != "" and mark == "s":
                        ax.plot(x, y, "x", ms=3.5, color=color, zorder=5)
                if pairs:
                    ax.plot(*zip(*pairs), c=color, lw=1, alpha=0.6)
            if met == "peak":
                threshold(ax)
                ax.set_xlabel("N")
            ticks = [9, 19, 31, 47, 63] if len(sizes) > 4 else sizes
            ax.set_xticks(ticks)
            if i < 2:
                ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel(["CPU (s)", "RSS (MiB)", "Peak error (%)"][i])
    legend(
        f,
        [
            line("Lift", L),
            line("S-II-P", S),
            line("Pass", INK, "", "o"),
            line("Miss", INK, "", "x"),
            line("Stopped", GREY, "", "s"),
            line("1% limit", RED, "--"),
        ],
    )
    save(
        f,
        "sizes",
        "What survives beyond the two-block workspace?",
        "D = 5     Both algorithms switch to the inherited spatial implementation above N = 9. Points use the first trial. Costs of stopped runs cover only the attempted prefix.",
        "A cross inside a square indicates a miss before a stop. Lines connect measured points only. Compare runtimes for complete passing pairs within the same panel.",
    )


def sensitivity():
    f, a = fig(2, 2, hs=0.36, ws=0.20)
    for j, t in enumerate("bd"):
        c = "9" + t + "uniform"
        rs = ref(c, 75)
        a[0, j].set_title("V = " + ("0" if not j else "0.5"))
        for i, ax in enumerate(a[:, j]):
            kicks(ax, rs, True)
            if i:
                ax.set_xlabel("Event index")
        for m, col in zip(("lift", "siip"), COL):
            rows = ev(job(c, 75, m))
            if not rows:
                continue
            x = vals(rows, "event")
            for k, ls in (("z_error", "-"), ("z_omitted_error", "--")):
                a[0, j].plot(x, vals(rows, k) * 1e4, c=col, ls=ls, lw=1.4)
            h = [r for r in rows if r["est_error"] and int(r["event"]) > 0]
            for k, ls in (("true_defect", "-"), ("est_error", "--")):
                a[1, j].plot(
                    vals(h, "event"), np.maximum(vals(h, k), 1e-13), c=col, ls=ls, marker=".", ms=5
                )
        z = ev(job(c, 75, "lift"))
        if z:
            a[0, j].plot(vals(z, "event"), vals(z, "z_signal") * 1e4, c=GREY, ls=":")
        a[1, j].set_yscale("log")
    a[0, 0].set_ylabel("Site Z vector error  (× 10⁻⁴)")
    a[1, 0].set_ylabel("Frobenius norm")
    legend(
        f,
        [
            line("Lift", L),
            line("S-II-P", S),
            line("Control separation", GREY, ":"),
            line("Exact comparison", INK),
            line("Alternative comparison", INK, "--"),
        ],
    )
    save(
        f,
        "signal",
        "Does the solution follow the bath signal?",
        "N = 9     D = 75     p = 7.5e-6     Top panels show distances to the full site magnetizations (solid) and to the kick-only control (dashed).",
        "Lower panels compare the true density defect (solid) with the error in its compressed estimate (dashed) at checkpoints. Both include all physical sectors.",
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with PdfPages(OUT / "panels.pdf", metadata={"CreationDate": None}) as pdf:
        trajectories(9, 5)
        trajectories(11, 5)
        trajectories(9, 75, "uniform")
        trajectories(9, 75, "half")
        grouped()
        support()
        ablations()
        scaling()
        sensitivity()
    (OUT / "headers.json").write_text(json.dumps(pages))
