"""Draw one journal-width vector figure and its matching 450 dpi raster."""

import argparse
import csv
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
FLOOR = 1e-6
DPI = 450
FIGSIZE = (7.2, 6.34)
INK = "#162833"
GREY = "#596772"
LIGHT = "#dce3e6"
SHADE = "#e4eaee"
LIFT = "#BD470D"
SIIP = "#006AA8"
TICK = np.arange(1, 5)
DASH = (0, (3.1, 2.1))


def read(folder=HERE):
    with (folder / "per_map.csv").open() as f:
        allrows = list(csv.DictReader(f))
    assert len(allrows) == 16
    groups = [[r for r in allrows if r["case"] == c] for c in "abcd"]
    assert all([int(r["k"]) for r in rows] == list(TICK) for rows in groups)
    return groups


def vals(rows, k):
    return np.array([float(r[k]) for r in rows])


def axis_style(ax, row, col):
    ax.set_xlim(0.74, 4.26)
    ax.set_xticks(TICK)
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.44, color=LIGHT)
    ax.tick_params(axis="x", length=2.2, width=0.55, pad=3, color="#9aaab3", labelsize=7.35)
    ax.tick_params(axis="y", length=0, pad=4, labelsize=7.5, labelleft=col == 0)
    for name, s in ax.spines.items():
        s.set_visible(name in ("left", "bottom"))
        s.set_color("#a9b6bd")
        s.set_linewidth(0.5)
    if row == 0:
        ax.set_ylim(5e-7, 0.59)
        ax.set_yticks(
            [1e-6, 1e-4, 1.0e-2, 0.1], [r"$\leq 10^{-6}$", r"$10^{-4}$", r"$10^{-2}$", r"$10^{-1}$"]
        )
        ax.axhspan(0.1, 0.59, color=SHADE, zorder=-2, lw=0)
        ax.axhline(0.1, lw=0.54, c="#a6b3bb", zorder=1)
    elif row == 1:
        ax.set_ylim(4e-7, 125)
        ax.set_yticks(
            [1.0e-6, 1.0e-4, 0.01, 1, 100], [r"$10^{-6}$", r"$10^{-4}$", r"$10^{-2}$", "1", "100"]
        )
        ax.axhline(1, linestyle=(0, (4, 3)), lw=0.85, c=GREY, zorder=1, gid="limit")
    else:
        ax.set_ylim(0.031, 2.5)
        ax.set_yticks([0.04, 0.1, 0.25, 0.5, 1, 2], ["0.04", "0.1", "0.25", "0.5", "1", "2"])


def loss(ax, rows):
    for w, c, marker, size, style in [
        (6, GREY, "s", 4.6, (0, (1.6, 1.55))),
        (4, INK, "o", 2.9, "-"),
    ]:
        y = np.maximum(FLOOR, vals(rows, f"loss{w}"))
        ax.plot(TICK, y, ls=style, color=c, lw=1.05, gid=f"loss{w}-line", zorder=2)
        ax.plot(
            TICK,
            y,
            ls="none",
            marker=marker,
            ms=size,
            mec=c,
            mew=0.65,
            mfc="white" if w == 6 else INK,
            gid=f"loss{w}",
            zorder=3 if w == 6 else 4,
        )


def curve(ax, rows, method, key):
    c, shape, size = (LIFT, "o", 3.65) if method == "lift" else (SIIP, "s", 5.35)
    y = vals(rows, method + "_" + key)
    assert min(y) > 0
    hits = [i for i, q in enumerate(rows) if q[method + "_first_miss"] == "True"]
    assert len(hits) <= 1
    fail = hits[0] if hits else None
    stop = fail + 1 if hits else len(y)
    if key == "wall_s":
        lo = vals(rows, method + "_wall_min_s")
        hi = vals(rows, method + "_wall_max_s")
        ax.fill_between(TICK, lo, hi, color=c, alpha=0.23, linewidth=0, gid=method + "-range")
    ax.plot(TICK[:stop], y[:stop], c=c, lw=1.16, zorder=2, gid=method + "-solid")
    if hits:
        ax.plot(TICK[fail:], y[fail:], c=c, lw=1.14, ls=DASH, zorder=2, gid=method + "-after")
    use = np.arange(len(y)) != fail if hits else np.ones(len(y), bool)
    ax.plot(
        TICK[use],
        y[use],
        ls="none",
        marker=shape,
        ms=size,
        mec=c,
        mew=0.85,
        mfc="white" if method == "siip" else c,
        zorder=4 if method == "lift" else 3,
        gid=method + "-points",
    )
    if hits:
        ax.plot(
            TICK[fail],
            y[fail],
            marker="x",
            ms=6,
            mew=1.55,
            color=c,
            zorder=6,
            ls="none",
            gid=method + "-miss",
        )


def key_line(color, marker=None, ms=4.1, hollow=False, ls="-"):
    return Line2D(
        [],
        [],
        ls=ls,
        marker=marker,
        markersize=ms,
        linewidth=1.1,
        markeredgewidth=0.85,
        mec=color,
        mfc="white" if hollow else color,
        color=color,
    )


def header(fig, y, title, items):
    text = fig.text(0.018, y, title, fontsize=9.4, weight="bold", va="center")
    handles, labels = zip(*items)
    legend = fig.legend(
        handles,
        labels,
        loc="center right",
        bbox_to_anchor=(0.991, y),
        ncol=len(labels),
        fontsize=7.35,
        frameon=False,
        handlelength=1.7,
        handletextpad=0.47,
        borderaxespad=0,
        columnspacing=1.35,
        borderpad=0,
    )
    return text, legend


def build(rows):
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "mathtext.fontset": "dejavusans",
            "text.color": INK,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "pdf.use14corefonts": False,
            "pdf.compression": 6,
            "axes.unicode_minus": True,
        }
    )
    fig = plt.figure(figsize=FIGSIZE, facecolor="white", dpi=144)
    axes = np.empty((3, 4), object)
    left, right = 0.085, 0.987
    gap = 0.025
    width = (right - left - 3 * gap) / 4
    for i, (base, height) in enumerate([(0.682, 0.213), (0.369, 0.208), (0.075, 0.188)]):
        for j, r in enumerate(rows):
            a = axes[i, j] = fig.add_axes([left + j * (width + gap), base, width, height])
            axis_style(a, i, j)
            if i == 0:
                letter = r[0]["case"]
                v = float(r[0]["V"])
                t = "0.01" if float(r[0]["t"]) == 0.01 else r"\ln 2"
                a.set_title(
                    rf"$\mathbf{{({letter})}}$    $V={v:g},\ t={t}$", pad=6, fontsize=8.9, color=INK
                )
                loss(a, r)
            else:
                for method in ("siip", "lift"):
                    curve(a, r, method, "error_pct" if i == 1 else "wall_s")
    heads = [
        header(
            fig,
            0.967,
            "Physical CMI loss (nats)",
            [
                (key_line(INK, "o", 2.9), r"$L_4$"),
                (key_line(GREY, "s", 4.6, True, (0, (1.6, 1.55))), r"$L_6$"),
                (Patch(fc=SHADE, ec="none"), r"Large loss  $\geq 0.1$"),
            ],
        ),
        header(
            fig,
            0.614,
            "Signed root error (%)",
            [
                (key_line(LIFT, "o", 3.65), "Local lift"),
                (key_line(SIIP, "s", 5.35, True), "S-II-P"),
                (key_line(GREY, ls=(0, (4, 3))), "1% limit"),
            ],
        ),
        header(
            fig,
            0.3,
            "Cumulative solver time (s)",
            [
                (key_line(GREY), "Median"),
                (Patch(fc="#d5e1eb", ec="none"), "Min–max"),
                (Line2D([], [], color=LIFT, ls="none", marker="x", mew=1.55, ms=5.7), "First miss"),
                (key_line(LIFT, ls=DASH), "After miss"),
            ],
        ),
    ]
    fig.text((left + right) / 2, 0.014, r"Bath update $k$", fontsize=8.5, ha="center", va="bottom")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text, legend in heads:
        assert text.get_window_extent(renderer).x1 + 6 < legend.get_window_extent(renderer).x0
    for artist in fig.findobj(mpl.text.Text):
        if artist.get_visible() and artist.get_text():
            box = artist.get_window_extent(renderer)
            if box.width and box.height:
                assert (
                    box.x0 >= 0
                    and box.y0 >= 0
                    and box.x1 <= fig.bbox.width
                    and box.y1 <= fig.bbox.height
                ), artist
    return fig, axes


def verify(axes, rows):
    """Read back all markers, line segments and uncertainty polygons."""
    for i, j in np.ndindex(3, 4):
        a = axes[i, j]
        assert a.get_yscale() == "log" and a.get_ylim() == axes[i, 0].get_ylim()
        np.testing.assert_array_equal(a.get_xticks(), TICK)
        d = {line.get_gid(): line for line in a.lines}

        def coords(name, x, y):
            line = d[name]
            np.testing.assert_array_equal(line.get_xdata(), x)
            np.testing.assert_array_equal(line.get_ydata(), y)
            for xy in zip(x, y):
                assert a.bbox.contains(*a.transData.transform(xy))

        if i == 0:
            for w in (4, 6):
                y = np.maximum(vals(rows[j], f"loss{w}"), FLOOR)
                for part in ("", "-line"):
                    coords(f"loss{w}" + part, TICK, y)
            continue
        if i == 1:
            assert list(d["limit"].get_ydata()) == [1, 1]
        for method in ("siip", "lift"):
            error = vals(rows[j], method + "_guarded_pct")
            misses = np.flatnonzero(error >= 1)
            split = misses[0] if misses.size else len(TICK)
            ok = np.arange(len(TICK)) != split
            values = vals(rows[j], method + ("_error_pct" if i == 1 else "_wall_s"))
            coords(method + "-points", TICK[ok], values[ok])
            coords(method + "-solid", TICK[: split + 1], values[: split + 1])
            if misses.size:
                coords(method + "-after", TICK[split:], values[split:])
                coords(method + "-miss", TICK[split : split + 1], values[split : split + 1])
                assert d[method + "-after"].is_dashed()
            else:
                assert method + "-miss" not in d and method + "-after" not in d
            if i == 2:
                poly = next(c for c in a.collections if c.get_gid() == method + "-range")
                pts = poly.get_paths()[0].vertices
                for k, r in enumerate(rows[j], 1):
                    v = pts[pts[:, 0] == k, 1]
                    assert (v.min(), v.max()) == (
                        float(r[method + "_wall_min_s"]),
                        float(r[method + "_wall_max_s"]),
                    )


def render(folder):
    rows = read(folder)
    fig, axes = build(rows)
    verify(axes, rows)
    title = "Canonical purification across four prepared bath layers"
    fig.savefig(
        folder / "four_regimes.pdf",
        metadata={"Title": title, "CreationDate": None, "Creator": "Matplotlib"},
    )
    fig.savefig(folder / "four_regimes.png", dpi=DPI, metadata={"Title": title})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=HERE)
    render(parser.parse_args().folder)
