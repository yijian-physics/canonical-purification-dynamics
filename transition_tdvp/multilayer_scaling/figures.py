"""Regenerate the full vector report from CSV, retaining true signed zero losses."""

import sys
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter, NullLocator
import pandas as pd
import numpy as np
from .config import HERE, OUT, COLUMNS, WEAK, DEPTH, save, sha

INK = "#162e40"
SUB = "#52687b"
RULE = "#d8e1e6"
ORANGE = "#bd450c"
BLUE = "#0067af"
TEAL = "#007d6a"
PURPLE = "#735294"
RED = "#a0344f"
ARMS = dict(lift=ORANGE, siip=BLUE)
WCOL = {"L4": INK, "L6": TEAL, "actual": PURPLE}
STYLE = dict(grid=False)
PAGE = (12.2, 8.65)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 9.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": RULE,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.compression": 6,
    }
)


def frame(n, title, subtitle, foot, rows=3, cols=4):
    fig, ax = plt.subplots(rows, cols, squeeze=False, figsize=PAGE)
    fig.subplots_adjust(left=0.081, right=0.979, bottom=0.124, top=0.765, wspace=0.21, hspace=0.20)
    fig.text(0.055, 0.942, title, weight="bold", size=18)
    fig.text(
        0.954,
        0.949,
        f"CANONICAL PURIFICATION     /     {n:02d}",
        ha="right",
        color=TEAL,
        size=9,
        weight="bold",
    )
    fig.text(0.055, 0.898, subtitle, color=SUB, size=11)
    fig.text(0.055, 0.038, foot, color=SUB, size=9.1)
    for a in ax.flat:
        a.tick_params(labelsize=8.7, length=2.5, pad=3)
        a.set_axisbelow(True)
        a.grid(axis="y", lw=0.65, color=RULE)
        a.xaxis.set_minor_locator(NullLocator())
    return fig, ax


def handle(label, color, marker=None, ls="-"):
    return Line2D([], [], lw=1.75, marker=marker, ms=5, color=color, ls=ls, label=label)


def legend(fig, items):
    fig.legend(
        handles=items,
        loc="center",
        bbox_to_anchor=(0.51, 0.856),
        ncol=len(items),
        frameon=False,
        handletextpad=0.5,
        columnspacing=1.65,
        fontsize=9.4,
    )


def candidates():
    return [handle("Local lift", ORANGE, "o"), handle("S-II-P", BLUE, "s")]


def colname(c, tag=""):
    v, t = COLUMNS[c]
    return (
        f"({c})  V = {v:g}   ·   t = "
        + ("0.01" if t == 0.01 else "ln 2")
        + ("\n" + tag if tag else "")
    )


def signed(a, small=True):
    a.set_yscale("asinh", linear_width=1e-6)
    a.set_ylim(-0.0000016, 2 if small else 16)
    a.set_yticks([0, 1e-5, 1e-4, 1e-2, 0.1, 1], ["0", "", r"$10^{-4}$", r"$10^{-2}$", "0.1", "1"])
    a.yaxis.set_minor_locator(NullLocator())
    a.axhline(1e-4, c=SUB, lw=0.8, ls=":")
    if small:
        a.axhline(0.1, c=SUB, lw=0.8, ls=":")


def err_axis(a):
    a.set_yscale("asinh", linear_width=0.001)
    a.set_ylim(-0.00015, 100)
    a.set_yticks([0, 0.01, 0.1, 1, 10, 100], ["0", "0.01", "0.1", "1", "10", "100"])
    a.yaxis.set_minor_locator(NullLocator())


def logy(a, bounds):
    a.set_yscale("log")
    a.set_ylim(bounds)
    a.yaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))


def bounds(values, minimum=0.000001):
    a = np.asarray(values)
    a = a[a > 0]
    return min(a.min() * 0.65, minimum), max(a.max() * 1.55, minimum * 10)


def line(a, x, y, **kwargs):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    (trace,) = a.plot(x, y, **kwargs)
    np.testing.assert_array_equal(x, trace.get_xdata())
    np.testing.assert_array_equal(y, trace.get_ydata())
    a._verified = getattr(a, "_verified", 0) + len(x)
    return trace


def mark(a, x, y, color, marker="x", **kw):
    line(a, [x], [y], color=color, marker=marker, ls="none", zorder=8, **kw)


def trajectory(a, x, y, c, m, first):
    x, y = np.array(x), np.array(y)
    k = np.flatnonzero(np.asarray(first) == 1)
    end = k[0] + 1 if len(k) else len(x)
    opts = dict(
        color=c,
        lw=1.55,
        ms=3.5 if len(x) > 5 else 5,
        marker="o" if m == "lift" else "s",
        mec="white",
        mew=0.45,
    )
    line(a, x[:end], y[:end], **opts)
    if len(k):
        line(a, x[end - 1 :], y[end - 1 :], ls=(0, (3, 2)), **opts)
        mark(a, x[end - 1], y[end - 1], c, ms=9, mew=2.2)


def archive():
    x = pd.read_csv(HERE.parent / "unified_four_regimes/per_map.csv", float_precision="round_trip")
    blocks = []
    for m in ARMS:
        blocks.append(
            pd.DataFrame(
                dict(
                    run="archive" + x.case,
                    method=m,
                    q=x.p,
                    k=x.k,
                    kind="map",
                    L4=x.loss4,
                    L6=x.loss6,
                    actual=x.interval_loss,
                    raw=x[m + "_error_pct"] / 100,
                    wall=x[m + "_wall_s"],
                    wall_min=x[m + "_wall_min_s"],
                    wall_max=x[m + "_wall_max_s"],
                    first=x[m + "_first_miss"].astype(int),
                )
            )
        )
    return pd.concat(blocks)


def overview(data, num, title, caption, pattern, n, d):
    groups = [data[data.run == pattern.format(c=c)] for c in COLUMNS]
    assert all(len(g) >= 2 * d * (n // 2) for g in groups)
    groups = [g[(g.kind != "input") & (g.k <= d * (n // 2))] for g in groups]
    groups = [g[g.layer <= d] if "layer" in g else g for g in groups]
    high = max(g.wall_max.max() for g in groups)
    low = min(g.wall_min.min() for g in groups)
    rotate = pattern.startswith("z")
    foot = (
        "Rotation gates appear halfway between layers.   "
        if rotate
        else "Vertical rules separate layers.   "
        if d > 1
        else "Archived measurements, four paired trials.   "
    )
    fig, axes = frame(
        num,
        title,
        f"N = {n}    /    {n // 2} maps per layer    /    {d} "
        + ("layer" if d == 1 else "layers")
        + "     •     "
        + caption,
        foot
        + "Loss uses a linear region around zero. Shading gives the timing range for repeated runs. Dashed lines continue after the first nonpass.",
    )
    legend(
        fig,
        [
            handle("4 sites", INK, "o"),
            handle("6 sites", TEAL, "s"),
            handle("Lift window", PURPLE, ".", ":"),
            *candidates(),
            handle("First nonpass", SUB, "x", "none"),
            handle("1% error", RED, None, "--"),
        ],
    )
    for col, (c, g) in enumerate(zip(COLUMNS, groups)):
        a, b, h = axes[:, col]
        q = g.q.iloc[0]
        label = ("p" if num == 1 else "q") + f" = {q:.7g}"
        a.set_title(colname(c, label), size=9.8, weight="bold", pad=8)
        signed(a)
        err_axis(b)
        b.axhline(1, ls="--", lw=1, color=RED)
        logy(h, (low * 0.75, high * 1.5))
        for axis in (a, b, h):
            last = (n // 2) * d
            axis.set_xlim(0.6 if d == 1 else 0.2, last + (0.4 if d == 1 else 0.8))
            ticks = (
                np.arange(1, last + 1) if d == 1 else [1] + list(range(n // 2, last + 1, n // 2))
            )
            axis.set_xticks(ticks)
            if axis != h:
                axis.tick_params(labelbottom=False)
            if col:
                axis.tick_params(labelleft=False)
            for left in range(n // 2, last, n // 2):
                axis.axvline(left + 0.5, ls="-", lw=0.95, c=RULE, zorder=0)
        h.set_xlabel("Bath map")
        x = g[g.method == "lift"]
        for w, color in WCOL.items():
            part = x[x[w].notna()]
            line(
                a,
                part.k + 0.5 * (part.kind == "rotate"),
                part[w],
                color=color,
                ls=":" if w == "actual" else "-",
                lw=1.45,
                marker={"L4": "o", "L6": "s", "actual": "."}[w],
                ms=3.7,
                mfc="white" if w == "L6" else color,
                mew=0.9,
            )
        for m, color in ARMS.items():
            r = g[g.method == m]
            x = r.k + 0.5 * (r.kind == "rotate")
            assert (r.wall_min <= r.wall).all() and (r.wall <= r.wall_max).all()
            h.fill_between(x, r.wall_min, r.wall_max, color=color, alpha=0.12, lw=0)
            trajectory(b, x, 100 * r.raw, color, m, r["first"])
            trajectory(h, x, r.wall, color, m, r["first"])
    for ax, name in zip(
        axes[:, 0], ["CMI loss (nats)", "Signed-root error (%)", "Solver wall time (s)"]
    ):
        ax.set_ylabel(name, labelpad=7)
    return fig


def scaling(summary, num, by_size):
    sub = (
        summary[(summary.protocol == "r") & summary.run.str.startswith("r") & (summary.depth == 5)]
        if by_size
        else summary[
            (summary.N == 9) & (summary.D == summary.depth) & summary.run.str.startswith("s")
            | ((summary.run.isin(["r9a", "r9c"])) & (summary.depth == 1))
        ]
    )
    xname, label = ("N", "Spins") if by_size else ("depth", "Subdivisions")
    fig, axes = frame(
        num,
        "Repeated bath by chain length" if by_size else "One weak endpoint by subdivision",
        "Five layers at the original probabilities. Columns (b) and (d) project after layer one."
        if by_size
        else f"N = 9    /    4 maps per layer    /    Target p★ = {WEAK:.8f}. The physical endpoint is identical across depths.",
        "Open triangles show no miss by the last observed map. Crosses indicate incomplete runs. Peak, cost and bond stop at the last graded prefix.",
        rows=4,
    )
    fig.subplots_adjust(hspace=0.24)
    legend(
        fig,
        [
            *candidates(),
            handle("No miss yet", SUB, "^", "none"),
            handle("Budget stop", SUB, "x", "none"),
            handle("1% error", RED, None, "--"),
        ],
    )
    for col, c in enumerate(COLUMNS):
        a, b, h, u = axes[:, col]
        a.set_title(
            colname(c, "q = " + ("0.5" if c in "bd" else "0.0099502")) if by_size else colname(c),
            size=10,
            weight="bold",
            pad=7,
        )
        logy(b, (0.01, 100))
        b.axhline(1, ls="--", lw=1, color=RED)
        logy(h, bounds(sub.wall, 0.1))
        ticks = (
            [9, 13, 17, 25, 33, 65] if by_size and c != "d" else [9, 11, 13] if by_size else DEPTH
        )
        logy(a, (0.8, 210))
        logy(u, (2, 1600))
        for ax in axes[:, col]:
            ax.set_xscale("log")
            ax.set_xlim(ticks[0] * 0.93, ticks[-1] * 1.09)
            ax.set_xticks(ticks, [str(v) for v in ticks])
            ax.xaxis.set_minor_locator(NullLocator())
            if ax != u:
                ax.tick_params(labelbottom=False)
            if col:
                ax.tick_params(labelleft=False)
        u.set_xlabel(label)
        for m, color in ARMS.items():
            g = sub[(sub.case == c) & (sub.method == m)].sort_values(xname)
            xs = g[xname]
            ys = g.first_miss.fillna(g.last_map)
            for axis, vals in zip((a, b, h, u), (ys, g.peak * 100, g.wall, g.output_bond)):
                valid = g.complete == 1
                if axis == a:
                    valid = g.first_miss.notna()
                line(
                    axis,
                    xs[valid],
                    vals[valid],
                    lw=1.25,
                    color=color,
                    marker="o" if m == "lift" else "s",
                    ms=4,
                )
                for z, v in zip(xs[~valid], vals[~valid]):
                    mark(axis, z, v, color, "^" if axis == a else "x", ms=6, mfc="white", mew=1.5)
    for a, l in zip(
        axes[:, 0], ["First miss (map)", "Peak error (%)", "Wall time (s)", "Peak output bond"]
    ):
        a.set_ylabel(l)
    return fig


def subdivision(events, num):
    fig, axes = frame(
        num,
        "Changing the path to the same density",
        "N = 9    /    Left pair V = 0.5, t = 0.01    /    Right pair V = 0.5, t = ln 2    /    Each point ends a full layer.",
        "Only full layers have a single effective probability. Dashed segments follow a miss. Bottom panels show lift in orange and S-II-P in blue.",
    )
    colors = ["#39404e", "#008575", "#db851a", "#0053a0", "#9e3969"]
    legend(
        fig,
        [handle(f"D = {d}", c, "o") for d, c in zip(DEPTH, colors)]
        + [handle("1% error", RED, None, "--")],
    )
    for i, (c, bath) in enumerate([("c", "s"), ("c", "h"), ("d", "s"), ("d", "h")]):
        target = WEAK if bath == "s" else 0.49
        a, b, u = axes[:, i]
        a.set_title(colname(c, f"p★ = {target:.6g}"), size=10, pad=8, weight="bold")
        for ax in [a, b, u]:
            logy(ax, (0.005, 100))
            ax.axhline(1, c=RED, lw=1, ls="--")
            if i:
                ax.tick_params(labelleft=False)
        for ax in (a, b):
            ax.set_xlim(-0.035 * target, 1.05 * target)
            ax.set_xticks([0, target / 2, target], ["0", f"{target / 2:.4g}", f"{target:.4g}"])
        a.tick_params(labelbottom=False)
        b.set_xlabel("Effective probability", labelpad=1)
        u.set_xscale("log")
        u.set_xticks(DEPTH, list(map(str, DEPTH)))
        u.xaxis.set_minor_locator(NullLocator())
        u.set_xlabel("Subdivisions")
        for ax, (m, mc) in zip((a, b), ARMS.items()):
            y = []
            for d, cc in zip(DEPTH, colors):
                key = f"{bath}9{c}-{d}" if not (d == 1 and c == "c" and bath == "s") else "r9c"
                g = events[
                    (events.run == key)
                    & (events.method == m)
                    & (events["index"] == 4)
                    & (events.layer <= d)
                ]
                assert len(g) == d and abs(g.effective.iloc[-1] - target) < 2.0e-14
                y.append(100 * g.raw.iloc[-1])
                mask = (g.prefix != "pass").astype(int)
                trajectory(ax, g.effective, g.raw * 100, cc, m, mask.diff().fillna(mask))
            line(u, DEPTH, y, color=mc, marker="o" if m == "lift" else "s", lw=1.5, ms=4)
    for a, t in zip(axes[:, 0], ["Lift error (%)", "S-II-P error (%)", "Final error (%)"]):
        a.set_ylabel(t)
    fig.subplots_adjust(hspace=0.42)
    return fig


def grid(data, num):
    fig, axes = frame(
        num,
        "Small per-map loss and cumulative loss",
        "N = 11    /    25 maps    /    Six probabilities on each fixed preparation. Compare the same q across columns.",
        "Sums combine different windows and are not a net CMI change. The lower panels show peak error, including diagnostic continuation.",
    )
    legend(
        fig,
        [
            handle("4 sites", INK, "o"),
            handle("6 sites", TEAL, "s"),
            handle("Lift window", PURPLE, ".", ":"),
            *candidates(),
            handle("1% error", RED, None, "--"),
        ],
    )
    for i, c in enumerate(COLUMNS):
        a, b, h = axes[:, i]
        a.set_title(colname(c), weight="bold", size=10, pad=8)
        signed(a)
        signed(b, False)
        logy(h, (0.01, 100))
        h.axhline(1, color=RED, ls="--", lw=1)
        for ax in (a, b, h):
            ax.set_xscale("log")
            ax.set_xticks([0.0001, 0.001, WEAK], ["0.0001", "0.001", "0.00995"])
            ax.xaxis.set_minor_locator(NullLocator())
            if ax != h:
                ax.tick_params(labelbottom=False)
            if i:
                ax.tick_params(labelleft=False)
        h.set_xlabel("Per-map probability q")
        sub = data[
            (data.depth == 5)
            & (data.N == 11)
            & (data.case == c)
            & (data.run.str.startswith("g") | data.run.isin(["r11c", "r11a"]))
        ]
        for m, color in ARMS.items():
            g = sub[sub.method == m].sort_values("q")
            assert len(g) == 6 and g.complete.min() == 1
            line(
                h, g.q, 100 * g.peak, color=color, lw=1.6, marker="o" if m == "lift" else "s", ms=4
            )
        for w, color in WCOL.items():
            for ax, label in [(a, "peak"), (b, "sum")]:
                line(
                    ax,
                    g.q,
                    g[label + w.replace("L", "")],
                    color=color,
                    marker={"L4": "o", "L6": "s", "actual": "."}[w],
                    mfc="white" if w == "L6" else color,
                    lw=1.5,
                    ms=4,
                    ls=":" if w == "actual" else "-",
                )
    for a, l in zip(axes[:, 0], ["Peak loss (nats)", "Summed loss (nats)", "Peak error (%)"]):
        a.set_ylabel(l)
    return fig


def activity(data, num):
    fig, axes = frame(
        num,
        "Fixed-target drift and active evolution",
        "N = 11    /    q = 0.5    /    5 layers, 25 maps    /    Only the driven protocols rotate even sites, including both ends.",
        "Top panels show the Frobenius change in the physical density. Diamonds mark product rotations. Error and cost include all gates.",
    )
    legend(
        fig,
        [
            handle("Density change", TEAL, "o"),
            handle("Rotation", PURPLE, "D", "none"),
            *candidates(),
            handle("First nonpass", SUB, "x", "none"),
        ],
    )
    for i, key in enumerate(["r11b", "z11b", "r11d", "z11d"]):
        a, b, h = axes[:, i]
        a.set_title(
            colname(key[-1], "Driven" if key[0] == "z" else "Undriven"),
            weight="bold",
            pad=8,
            size=10,
        )
        g = data[(data.run == key) & (data.layer.between(1, 5))]
        for ax in (a, b, h):
            if i:
                ax.tick_params(labelleft=False)
            if ax != h:
                ax.tick_params(labelbottom=False)
            for k in [5.5, 10.5, 15.5, 20.5]:
                ax.axvline(k, color=RULE, lw=0.9)
            ax.set_xticks([1, 5, 10, 15, 20, 25])
        a.set_yscale("asinh", linear_width=0.0001)
        a.set_ylim(-0.00004, 1)
        a.set_yticks([0, 0.001, 0.01, 0.1, 1], ["0", "0.001", "0.01", "0.1", "1"])
        a.yaxis.set_minor_locator(NullLocator())
        err_axis(b)
        b.axhline(1, ls="--", lw=1, c=RED)
        logy(h, (0.0001, 300))
        h.set_xlabel("Bath map")
        for m, color in ARMS.items():
            r = g[g.method == m]
            gate = r.kind == "rotate"
            x = r.k + 0.5 * gate
            if m == "lift":
                line(a, x, r.change, color=TEAL, lw=1.5, marker="o", ms=3)
                line(a, x[gate], r.change[gate], color=PURPLE, ls="none", marker="D", ms=5)
            trajectory(b, x, 100 * r.raw, color, m, r["first"])
            trajectory(h, x, r.wall, color, m, r["first"])
    for a, l in zip(
        axes[:, 0], ["Density change", "Signed-root error (%)", "Solver wall time (s)"]
    ):
        a.set_ylabel(l)
    return fig


def diagnosis(data, summary, num):
    fig, axes = frame(
        num,
        "Why a weaker map can be harder",
        "N = 11    /    V = 0.5, t = 0.01    /    Five subdivisions to p★ = 0.009950166    /    q = 0.002006066",
        "Cold restarts use a fresh principal root. Diagnostic costs use the original evolving trajectories. Red lines on the right mark a held-out miss.",
        rows=2,
        cols=2,
    )
    fig.subplots_adjust(left=0.085, right=0.95, hspace=0.38, wspace=0.22)
    legend(
        fig,
        [*candidates(), handle("Fresh input", TEAL, ".", "-"), handle("1% error", RED, None, "--")],
    )
    runs = pd.read_csv(OUT / "restart.csv", float_precision="round_trip")
    for i, (m, c) in enumerate(ARMS.items()):
        g = runs[(runs.key == "s11c-5") & (runs.method == m)]
        a = axes[0, i]
        a.set_title(
            ("Local lift" if i == 0 else "S-II-P") + "     /     Live and fresh updates",
            size=11,
            weight="bold",
        )
        for left in [5.5, 10.5, 15.5, 20.5]:
            a.axvline(left, color=RULE, lw=1)
        a.axhline(1, color=RED, ls="--", lw=1)
        logy(a, (0.00005, 7))
        a.set_xticks([1, 5, 10, 15, 20, 25])
        a.set_xlabel("Bath map")
        a.set_ylabel("Signed-root error (%)")
        line(a, g.k, 100 * g.fresh, marker=".", lw=1.3, color=TEAL)
        event = data[(data.run == "s11c-5") & (data.method == m) & (data.kind == "map")]
        assert np.max(abs(g.propagated.to_numpy() - event.raw.to_numpy())) < 1e-7
        trajectory(a, event.k, 100 * event.raw, c, m, event["first"])
    ax, b = axes[1]
    ax.set_title("Single changes and the depth policy", weight="bold", size=11)
    ax.set_xlabel("Solver CPU time (s)")
    ax.set_ylabel("Guarded peak error (%)")
    ax.axhline(1, color=RED, ls="--", lw=1)
    logy(ax, (0.052, 6))
    ax.set_xlim(0, summary[summary.run.str.startswith("test-")].cpu.max() * 1.15)
    opts = {
        "s11c-5": "Default",
        "test-absolute": "Absolute",
        "test-second": "Second",
        "test-local": "Local",
        "test-budget": "Depth",
        "test-scale": "Scale",
        "test-seed": "Seed",
    }
    g = summary[
        (summary.depth == 5) & (summary.run.str.startswith("test-") | (summary.run == "s11c-5"))
    ]
    for _, row in g.iterrows():
        mark(
            ax,
            row.cpu,
            100 * row.max_upper,
            ARMS[row.method],
            "o" if row.method == "lift" else "s",
            ms=5,
        )
        if row.run in opts:
            offset = {
                "test-second": (6, -10),
                "test-local": (-28, 7),
                "test-budget": (-28, -13),
                "test-absolute": (6, -4),
                "test-seed": (6, 0),
            }.get(row.run, (-31, -3) if row.method == "lift" else (-10, 8))
            ax.annotate(
                opts[row.run],
                (row.cpu, 100 * row.max_upper),
                xytext=offset,
                textcoords="offset points",
                size=8,
            )
    b.set_title("Held-out S-II-P trajectories", weight="bold", size=11)
    b.set_ylabel("Guarded peak error (%)")
    b.set_xlabel("Default  →  depth policy")
    b.set_xticks([0, 1], ["Default", "Depth policy"])
    b.set_xlim(-0.1, 1.36)
    b.axhline(1, color=RED, ls="--", lw=1)
    logy(b, (0.01, 10))
    for _, r in summary[(summary.run.str.startswith("hold-")) & (summary.depth == 5)].iterrows():
        key = r.run[5:]
        base = summary[
            (summary.run == key) & (summary.depth == 5) & (summary.method == "siip")
        ].iloc[0]
        assert r.complete == base.complete == 1
        vals = 100 * np.array([base.max_upper, r.max_upper])
        line(b, [0, 1], vals, color=BLUE if vals[1] < 1 else RED, marker=".", lw=1.2, alpha=0.8)
        if key in ["r13c", "s9d-5"]:
            b.annotate(
                key,
                (1, vals[-1]),
                xytext=(5, {"r11c": -13, "r13c": 5, "s9d-5": -9, "z9d": 3}[key]),
                textcoords="offset points",
                size=8,
            )
    return fig


def lengths(data, summary, num):
    fig, axes = frame(
        num,
        "Small losses over many updates",
        "V = 0.5    /    Left panels follow a fixed q = 0.00025 for five layers at t = 0.01. Right panels hold N = 11 fixed.",
        "The sum covers different windows. Bars on the left show observer uncertainty. On the right, the 20-layer split reaches exactly the one-layer weak endpoint.",
        rows=2,
        cols=2,
    )
    fig.subplots_adjust(hspace=0.37)
    legend(
        fig,
        [
            *candidates(),
            handle("Peak, 4 sites", INK, "o"),
            handle("Sum, 4 sites", PURPLE, "s"),
            handle("1% error", RED, None, "--"),
        ],
    )
    (a, b), (h, l) = axes
    rows = summary[
        (summary.depth == 5)
        & (summary.run.str.startswith("long") | summary.run.isin(["g9c-1", "g11c-1"]))
    ].sort_values("N")
    t = rows[rows.method == "lift"]
    a.set_title("Fixed map probability, increasing size", size=11, weight="bold")
    b.set_title("Weak endpoint in 100 maps    /    t = 0.01", size=11, weight="bold")
    h.set_title("Accuracy after five layers", size=11, weight="bold")
    l.set_title("Late input in 25 maps    /    t = ln 2", size=11, weight="bold")
    for ax in (a, h):
        ax.set_xscale("log")
        ax.set_xlim(8, 76)
        ax.set_xticks([9, 11, 13, 17, 25, 33, 65], ["9", "11", "13", "17", "25", "33", "65"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Spins")
    for col, e, color, m in [
        ("peak4", t.upper4 - t.peak4, INK, "o"),
        ("sum4", t.sumRad4, PURPLE, "s"),
    ]:
        line(a, t.N, t[col], color=color, marker=m, lw=1.6, ms=4)
        a.errorbar(t.N, t[col], yerr=e, fmt="none", ecolor=color, capsize=3, lw=1.25)
    logy(a, (1.0e-6, 0.003))
    a.axhline(1e-4, c=SUB, ls=":", lw=1)
    a.set_ylabel("Loss (nats)")
    for ax in (b, h, l):
        ax.axhline(1, ls="--", lw=1, color=RED)
        ax.set_ylabel("Signed-root error (%)" if ax != h else "Guarded peak error (%)")
    logy(h, (0.05, 6))
    for m, color in ARMS.items():
        r = rows[rows.method == m]
        line(h, r.N, 100 * r.max_upper, color=color, marker="o" if m == "lift" else "s", ms=4)
    for ax, key in [(b, "s11c-20"), (l, "low11d-0")]:
        g = data[(data.run == key) & (data.kind == "map")]
        ax.set_title(
            ax.get_title().split(", q")[0] + f", q = {g.q.iloc[0]:.7g}", size=11, weight="bold"
        )
        ax.set_xlabel("Bath map")
        err_axis(ax)
        ax.set_ylim(-0.0002, 9 if ax == b else 2)
        for m, color in ARMS.items():
            r = g[g.method == m]
            trajectory(ax, r.k, 100 * r.raw, color, m, r["first"])
    return fig


def render(selected=None):
    data = pd.read_csv(OUT / "per_map.csv", float_precision="round_trip")
    summary = pd.read_csv(OUT / "summary.csv", float_precision="round_trip")
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    desc = [
        (
            "archive",
            "One layer from the frozen archive",
            "Original probabilities and archived four-trial costs.",
            "archive{c}",
            9,
            1,
        ),
        (
            "repeat",
            "Repeated original bath",
            "q = p₀ in every layer. Half mixing fixes the exact target after the first layer.",
            "r13{c}",
            13,
            5,
        ),
        (
            "split",
            "One weak endpoint in five layers",
            f"Target p★ = {WEAK:.8f} on every preparation. Each map uses the smaller q shown below.",
            "s11{c}-5",
            11,
            5,
        ),
        (
            "near",
            "Subdivision near half mixing",
            "Target p★ = 0.49. The finite depth factorization stays strictly below half mixing.",
            "h11{c}-5",
            11,
            5,
        ),
        (
            "weak",
            "Weak maps on four preparations",
            "Same map probability in all four columns. Preparation time stays fixed.",
            "g11{c}-1",
            11,
            5,
        ),
        (
            "driven",
            "Product rotations between bath layers",
            "π/4 about Z on all even sites. The target continues to evolve at q = 0.5.",
            "z11{c}",
            11,
            5,
        ),
    ]
    pages = [
        (name, lambda n, args=args: overview(archive() if n == 1 else data, n, *args))
        for name, *args in desc
    ]
    pages.extend(
        [
            ("size", lambda n: scaling(summary, n, True)),
            ("depth", lambda n: scaling(summary, n, False)),
            ("endpoints", lambda n: subdivision(data, n)),
            ("loss", lambda n: grid(summary, n)),
            ("drift", lambda n: activity(data, n)),
            ("diagnosis", lambda n: diagnosis(data, summary, n)),
        ]
    )
    pages.append(("small-loss", lambda n: lengths(data, summary, n)))
    info = dict(
        source={
            ("archive_per_map.csv" if p.parent != OUT else p.name): sha(p)
            for p in (
                OUT / "summary.csv",
                OUT / "per_map.csv",
                OUT / "restart.csv",
                HERE.parent / "unified_four_regimes/per_map.csv",
            )
        },
        pages={},
    )
    with PdfPages(
        folder / "comparison.pdf",
        metadata={
            "Title": "Canonical purification across lengths and depths",
            "CreationDate": None,
        },
    ) as pdf:
        for n, (name, make) in enumerate(pages, 1):
            if selected and name not in selected:
                continue
            fig = make(n)
            for a in fig.axes:
                assert getattr(a, "_verified", 0) > 0
                for obj in a.lines:
                    if obj.get_transform() != a.transData:
                        continue
                    x = np.asarray(obj.get_xdata(), dtype=float)
                    assert np.all((x >= a.get_xlim()[0]) & (x <= a.get_xlim()[1])), (
                        name,
                        a.get_xlim(),
                        x,
                    )
                    y = np.asarray(obj.get_ydata(), dtype=float)
                    assert np.all((y >= a.get_ylim()[0]) & (y <= a.get_ylim()[1])), (
                        name,
                        a.get_ylim(),
                        y,
                    )
            info["pages"][name] = sum(a._verified for a in fig.axes)
            pdf.savefig(fig)
            fig.savefig(folder / (name + ".png"), dpi=320)
            plt.close(fig)
            print(n, name, info["pages"][name], flush=True)
    save(folder / "checks.json", info)


if __name__ == "__main__":
    render(sys.argv[1:])
