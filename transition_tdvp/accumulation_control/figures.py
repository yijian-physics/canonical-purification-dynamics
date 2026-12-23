"""Rebuild checked, vector-only comparisons directly from the measurement tables."""

import numpy as np
import pandas as pd
from ..multilayer_scaling.figures import (
    frame,
    signed,
    logy,
    line,
    mark,
    legend,
    handle,
    plt,
    PdfPages,
    INK,
    SUB,
    RED,
    NullLocator,
)
from .design import OUT, JOBS, SERIAL, ARMS, save, sha

COLORS = dict(lift="#bb5514", siip="#537ebc", depth="#88528f", local="#007962", projected="#132d55")
NAMES = dict(zip(ARMS, ["Lift", "S-II-P", "Depth rule", "Adaptive lift", "Occupancy S-II-P"]))
SYMS = dict(zip(ARMS, ["o", "s", "^", "D", "v"]))
COLORS["seed"] = "#ab3151"
SYMS["seed"] = "P"
NAMES["projected"] = "Full S-II-P"
NAMES["seed"] = "Seed only"
COMPARE = ARMS + ["seed"]
METHODS = [handle(NAMES[m], COLORS[m], SYMS[m]) for m in COMPARE]


def error(a, high=95):
    a.set_yscale("asinh", linear_width=0.001)
    a.set_ylim(-0.00023, high)
    ticks = [v for v in [0, 0.01, 0.1, 1, 10] if v < high]
    a.set_yticks(ticks, [str(v).lstrip("0") if v else "0" for v in ticks])
    a.yaxis.set_minor_locator(NullLocator())
    a.axhline(1, ls="--", lw=0.9, c=RED)


def style(m, ms=3.5):
    return dict(color=COLORS[m], lw=1.35, marker=SYMS[m], ms=ms, mec="white", mew=0.42)


def progress(a, r, y, m):
    x = r.k.to_numpy() + np.where(r.op == "rotate", 0.5, 0)
    y = np.array(y)
    hits = np.flatnonzero(r["first"])
    end = hits[0] + 1 if len(hits) else len(x)
    line(a, x[:end], y[:end], **style(m))
    if len(hits):
        line(a, x[end - 1 :], y[end - 1 :], color=COLORS[m], lw=1.1, ls="--")
        mark(a, x[end - 1], y[end - 1], COLORS[m], ms=7, mew=2)
    if len(r) and r.iloc[-1].k < r.iloc[-1].M:
        mark(a, x[-1], y[-1], COLORS[m], marker="s", mfc="none", ms=6, mew=1.2)


def overview(n, title, keys, E):
    desc = "Top row shows physical loss on common windows and both lift supports. All policies start from the same physical root in each column."
    foot = "Shading alternates layers. Stars mark rotations. Crosses mark first misses. Dashes continue failed paths. Open squares mark budget stops. The red line is 1%."
    fig, axes = frame(n, title, desc, foot)
    legend(fig, METHODS + [handle("4 sites", INK), handle("6 sites", "#838e93", ls="--")])
    for i, k in enumerate(keys):
        j = JOBS[k]
        a, b, c = axes[:, i]
        r = E[E.run == k]
        assert len(r)
        N, V, t, q, M, w = (j[f] for f in ["n", "v", "t", "q", "M", "m"])
        a.set_title(
            f"N = {N}     V = {V:g}     t = {t:.5g}\nq = {q:.6g}", size=9.7, weight="bold", pad=8
        )
        signed(a)
        error(b)
        logy(c, (1.0e-5, 1200))
        c.set_yticks([0.0001, 0.01, 1, 100])
        for h in (a, b, c):
            for u in range(w, M, 2 * w):
                h.axvspan(u + 0.5, u + w + 0.5, color="#eef3f6", zorder=-4)
            h.set_xlim(-0.45, M + 0.55)
            h.set_xticks(np.arange(0, M + 1, w * max(1, j["depth"] // 5)))
            h.tick_params(labelleft=i == 0, labelbottom=h is c)
        x = r[(r.method == "lift") & (r.j >= 0)]
        assert x.k.max() == M
        for field, col, ls in [("L4", INK, "-"), ("L6", "#838e93", "--")]:
            line(a, x.k, x[field], lw=1.6, color=col, ls=ls)
        for m in COMPARE:
            z = r[r.method == m]
            if m in ("lift", "local"):
                u = z[z.j >= 0]
                line(a, u.k, u.actual, **style(m, 3.1))
            progress(b, z, z.raw * 100, m)
            progress(c, z, z.cpu, m)
        for h in axes[:, i]:
            for u in r.loc[(r.method == "lift") & (r.op == "rotate"), "k"]:
                h.plot(u + 0.5, 0.955, "*", ms=5, c=SUB, transform=h.get_xaxis_transform())
        c.set_xlabel("Bath map")
    for label, h in zip(["CMI loss (nats)", "Root error (%)", "Solver CPU (s)"], axes[:, 0]):
        h.set_ylabel(label)
    return fig


def depth(n, S, E):
    fig, axes = frame(
        n,
        "One endpoint, five discretizations",
        "The preparation is fixed. Each layer applies the same q to every pair. The final effective probability is 0.00995017.",
        "Upper panels show maxima over all events. Lower panels show the error after each complete layer at N = 11 and V = 0.5, including previously failed paths.",
        2,
        4,
    )
    fig.subplots_adjust(hspace=0.48)
    legend(fig, METHODS)
    for a, key in zip(axes[0], ["9a", "9c", "11a", "11c"]):
        a.set_title(
            f"N = {key[:-1]}    V = {JOBS['r' + key]['v']:g}    t = 0.01", weight="bold", size=10
        )
        error(a, 12)
        labels = [f"r{key}-one"] + [f"s{key}-{d}" for d in [2, 5, 10, 20]]
        for m in COMPARE:
            y = S.loc[(S.run.isin(labels)) & (S.method == m)].sort_values("depth")
            assert len(y) == 5 and y.complete.all()
            line(a, np.arange(5), 100 * y.guarded, **style(m, 5))
        a.set_xticks(range(5), [1, 2, 5, 10, 20])
        a.set_xlabel("Layers")
    axes[0, 0].set_ylabel("Guarded peak (%)")
    for a, d in zip(axes[1], [2, 5, 10, 20]):
        error(a, 12)
        k = f"s11c-{d}"
        a.set_title(f"D = {d}    q = {JOBS[k]['q']:.5g}", weight="bold", size=10)
        for m in COMPARE:
            y = E[(E.run == k) & (E.method == m) & (E.effective.notna())]
            assert len(y) == d
            line(a, y.effective * 100, y.raw * 100, **style(m, 4))
        a.set_xlabel("Effective probability (%)")
        a.set_xlim(0, 1.035)
    axes[1, 0].set_ylabel("Raw error (%)")
    return fig


def diagnostic(n):
    fig, axes = frame(
        n,
        "What remains after a sweep?",
        "The same physical basis is used for fresh and propagated errors. Cold probes use the reference input only in a separate experiment.",
        "The 20-layer series samples the first pair. Driven probes span two supports. Missing dots indicate unsampled maps or unresolved directions.",
        3,
        3,
    )
    legend(fig, METHODS)
    R = pd.concat([pd.read_csv(OUT / name) for name in ("restart.csv", "seed_restart.csv")])
    for i, (k, name) in enumerate(
        [
            ("s11c-5", "5 layers  ·  N = 11"),
            ("s11c-20", "20 layers  ·  N = 11"),
            ("z9d", "Driven half mixing  ·  N = 9"),
        ]
    ):
        a, b, c = axes[:, i]
        a.set_title(name, size=10, weight="bold")
        error(a, 60)
        error(b, 60)
        c.set_ylim(-1.08, 1.08)
        c.set_xlabel("Bath map")
        for m in COMPARE:
            y = R[(R.key == k) & (R.method == m)]
            for h, f, scale in [(a, "fresh", 100), (b, "propagated", 100), (c, "cos_layer", 1)]:
                r = y.dropna(subset=[f])
                if len(r):
                    line(h, r.k, r[f] * scale, **style(m, 4.7), ls="-" if i == 0 else "none")
    for h, s in zip(axes[:, 0], ["Fresh error (%)", "Propagated error (%)", "Same-pair cosine"]):
        h.set_ylabel(s)
    return fig


def size(n, S):
    fig, axes = frame(
        n,
        "Long chains under weak updates",
        "Five layers at fixed q = 0.00025 and t = 0.01. Each layer contains (N − 1) / 2 updates. The red line marks the guarded acceptance limit.",
        "Open squares end incomplete trajectories. Ranks exclude the common input and include untouched exterior bonds. Timings come from concurrent runs.",
        2,
        3,
    )
    legend(fig, METHODS)
    fig.subplots_adjust(hspace=0.38, wspace=0.29)
    for i, case in enumerate("ac"):
        a, b, c = axes[i]
        error(a, 20)
        logy(b, (0.08, 700))
        logy(c, (3, 370))
        c.set_yticks([4, 10, 32, 100, 256])
        for h, label in zip(axes[i], ["Guarded peak (%)", "Solver CPU (s)", "Peak output rank"]):
            h.set_title(f"V = {i * 0.5:g}   ·   {label}", size=10, weight="bold")
            h.set_xticks(range(8), [9, 11, 13, 15, 17, 25, 33, 65])
            h.set_xlabel("Spins")
        for m in COMPARE:
            z = S[(S.kind == "length") & (S.case == case) & (S.method == m)].sort_values("n")
            assert len(z) == 8
            for h, col, f in [(a, "guarded", 100), (b, "cpu", 1), (c, "output_rank", 1)]:
                line(h, range(8), z[col] * f, **style(m, 5))
                for ii, done in enumerate(z.complete):
                    if not done:
                        mark(h, ii, z.iloc[ii][col] * f, COLORS[m], "s", mfc="none", ms=7)
    return fig


def timing(n):
    T = pd.read_csv(OUT / "cost.csv")
    fig, axes = frame(
        n,
        "Accuracy at a measured cost",
        "Four alternating single-process repetitions. Each symbol is a full trajectory. Horizontal segments span the fastest and slowest repetitions.",
        "The red line is 1%. Crosses fail the full path. Only jointly passing prefixes enter speed comparisons. Both clocks include conversion.",
        2,
        4,
    )
    legend(fig, METHODS)
    fig.subplots_adjust(hspace=0.33, wspace=0.26)
    for i, (k, name) in enumerate(
        zip(SERIAL, ["5-way split", "20-way split", "Weak repeat", "One original layer"])
    ):
        a, b = axes[:, i]
        a.set_title(name + f"   ·   N = {JOBS[k]['n']}", size=10, weight="bold")
        error(a, 10)
        b.set_yscale("log")
        for m in COMPARE:
            y = T[(T.run == k) & (T.method == m)]
            g = y.groupby("k").median(numeric_only=True)
            z = y[y.k == y.k.max()]
            assert len(z) == 1
            x = z.cpu.median()
            p = z.guarded.max() * 100
            line(a, [z.cpu_min.min(), z.cpu_max.max()], [p, p], color=COLORS[m], lw=2)
            mark(a, x, p, COLORS[m], SYMS[m], ms=6)
            if not z.pass_prefix.all():
                mark(a, x, p, RED, ms=10, mew=1.35)
            line(b, g.index, g.wall, color=COLORS[m], lw=1.6)
        a.set_xscale("log")
        a.set_xlabel("CPU (s)")
        a.margins(x=0.19)
        ticks = [[0.25, 0.5, 1, 2], [1, 2, 4, 8], [0.2, 0.3, 0.4, 0.6], [0.14, 0.2, 0.3]][i]
        a.xaxis.set_minor_locator(NullLocator())
        a.set_xticks(ticks, [f"{t:g}" for t in ticks])
        b.set_xlabel("Bath map")
        b.yaxis.set_minor_locator(NullLocator())
    axes[0, 0].set_ylabel("Guarded peak (%)")
    axes[1, 0].set_ylabel("Median wall time (s)")
    return fig


def build():
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    E = pd.read_csv(OUT / "per_map.csv", low_memory=False)
    S = pd.read_csv(OUT / "summary.csv")

    def seed(filename):
        data = pd.read_csv(OUT / filename, low_memory=False)
        data = data[data.tag == "seed"].copy()
        data["method"] = "seed"
        data["run"] = data.parent
        return data

    E = pd.concat([E, seed("economy_events.csv")], ignore_index=True)
    S = pd.concat([S, seed("economy.csv")], ignore_index=True)
    pages = {}
    with PdfPages(
        folder / "comparison.pdf",
        metadata={
            "CreationDate": None,
            "ModDate": None,
            "Title": "Suppression of error across repeated local channels",
        },
    ) as pdf:

        def emit(name, fig):
            count = sum(getattr(a, "_verified", 0) for a in fig.axes)
            assert count > 0
            pages[name] = count
            fig.canvas.draw()
            for t in fig.texts:
                bbox = t.get_window_extent()
                assert (
                    bbox.x0 >= 0
                    and bbox.x1 <= fig.bbox.x1
                    and bbox.y0 >= 0
                    and bbox.y1 <= fig.bbox.y1
                ), (name, t)
            pdf.savefig(fig)
            fig.savefig(folder / (name + ".png"), dpi=320)
            plt.close(fig)
            print(name, count, flush=True)

        for n, (name, title, form) in enumerate(
            [
                ("repeat", "Five sweeps at the original probability", "r11{}"),
                ("driven", "Rotations between sweeps", "z11{}"),
                ("crossing", "Five sweeps approaching half mixing", "h11{}-5"),
                ("larger", "Original repeats on thirteen spins", "r13{}"),
            ],
            1,
        ):
            emit(name, overview(n, title, [form.format(c) for c in "abcd"], E))
        emit("depth", depth(5, S, E))
        emit("restart", diagnostic(6))
        emit("length", size(7, S))
        emit("cost", timing(8))
    save(
        folder / "checks.json",
        dict(
            pages=pages,
            sources={
                x: sha(OUT / x)
                for x in [
                    "summary.csv",
                    "per_map.csv",
                    "restart.csv",
                    "seed_restart.csv",
                    "cost.csv",
                    "economy_events.csv",
                    "economy.csv",
                ]
            },
        ),
    )


if __name__ == "__main__":
    build()
