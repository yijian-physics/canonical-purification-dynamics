"""Rebuild accuracy and work claims from only the fresh ablation records."""

import csv
import gzip
from pathlib import Path
import numpy as np
from ..dynamical_markov.model import TIMES

OUT = Path(__file__).with_name("accuracy_data")


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return list(csv.DictReader(f))


def audit():
    trials = read(OUT / "grid.csv")
    history = read(OUT / "steps.csv.gz")

    def key(r):
        return int(r["n"]), r["variant"]

    expected = {
        (n, k) for n in [5, 7] for k in ("v1", "trim", "cap4", "cap8", "short", "damped", "tight")
    }
    expected.update((7, k) for k in ("cap20", "cap32", "cap48", "rotated"))
    assert set(map(key, trials)) == set(map(key, history)) == expected and len(trials) == len(
        expected
    )
    for r in trials:
        n, name = key(r)
        end = 1.2 if name in ("rotated", "cap20", "cap32", "cap48") else 0.2
        line = [q for q in history if key(q) == key(r)]
        assert len(line) == int(r["steps"]) + 1 and float(r["limit"]) == end
        vals = {k: np.array([float(q[k]) for q in line]) for k in line[0] if k != "variant"}
        assert all(np.isfinite(a).all() for a in vals.values())
        t = vals["t"]
        common = vals["common"] == 1
        assert list(t[common]) == [0.0] + [c for c in TIMES if c <= end]
        assert (np.diff(t) > 0).all() and t[-1] == end and t[1] == 0.001
        err = vals["error"]
        assert float(r["peak"]) == max(err) and float(r["final"]) == err[-1]
        assert float(r["peak_t"]) == t[err.argmax()] and float(r["common"]) == max(err[common])
        assert min(err) >= 0 and max(vals["skew"]) < 1.0e-10 and max(vals["drift"]) < 1.0e-10
        assert (
            vals["rank"].max()
            == int(r["max_rank"])
            <= (int(name[3:]) if name.startswith("cap") else 80)
        )
        assert r["status"] == "complete" and r["backend"] == "open+coupled"
        assert float(r["seconds"]) > 0 and float(r["observer"]) > 0
        assert int(r["corrected"]) == int(r["forces"]) == int(r["solves"]) == vals["forces"][-1]
        assert int(r["forces"]) == 4 * (len(line) - 2) + 2 * int(r["retries"])
        assert (np.diff(vals["forces"][1:]) >= 4).all()
        assert str(bool(max(err) + 2.0e-6 < 0.01)) == r["passed"]
        assert (r["passed"] == "False") == (
            name in ("cap4", "cap20", "cap32") or (n == 7 and name == "short")
        )
    timing = read(OUT / "assembly.csv")
    assert len(timing) == 12
    for n in (5, 7):
        for i in range(3):
            pair = [q for q in timing if int(q["trial"]) == i and int(q["n"]) == n]
            assert [x["reuse"] for x in pair] == (
                ["True", "False"] if i % 2 == 0 else ["False", "True"]
            )
            for x in pair:
                assert int(x["builds"]) == (1 if x["reuse"] == "True" else int(x["frames"]))
                assert float(x["discrepancy"]) < 1.0e-12
                assert all(
                    0 < float(x[k]) <= float(x["elapsed"])
                    for k in ("source_s", "basis_s", "assembly_s")
                )
    print(
        len(trials), "ablations and holdout,", len(history), "states,", len(timing), "cache trials"
    )
    return trials, history


def figure():
    import matplotlib.pyplot as plt

    trials, history = audit()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    c = ["#b04931", "#d19114", "#006567"]
    for col, name in zip(c, ["cap20", "cap32", "cap48"]):
        q = [x for x in history if x["variant"] == name]
        t = np.array([float(x["t"]) for x in q])
        axes[0].plot(
            t, [100 * float(x["error"]) for x in q], color=col, lw=2, label="Cap " + name[3:]
        )
        axes[1].step(t, [float(x["rank"]) for x in q], where="post", color=col, lw=2)
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set(ylabel="Signed error (%)", title="Seven spins through 1.2")
    axes[1].set(ylabel="Largest stored bond", title="Rank selected by compression")
    for ax in axes[:2]:
        ax.set(xlabel="Physical time", xlim=(0, 1.2))
    ax = axes[-1]
    for n, col in [(5, "#5267a2"), (7, "#006567")]:
        points = [x for x in trials if float(x["limit"]) == 0.2 and int(x["n"]) == n]
        ax.scatter(
            [float(x["seconds"]) for x in points],
            [100 * float(x["peak"]) for x in points],
            color=col,
            label=f"N = {n}",
            s=33,
            zorder=5,
        )
        for x in points:
            name = x["variant"]
            if name in ("cap4", "short", "v1", "tight"):
                loc = (4, 5) if name != "tight" else (-26, -15) if n == 7 else (-28, 6)
                ax.annotate(
                    dict(cap4="Cap 4", short="12 iters", v1="V1", tight="Tighter")[name],
                    (float(x["seconds"]), 100 * float(x["peak"])),
                    xytext=loc,
                    textcoords="offset points",
                    fontsize=8,
                    color=col,
                )
    ax.set(
        xlabel="Solver time (s)",
        ylabel="Peak signed error (%)",
        title="Work through 0.2",
        xscale="log",
        yscale="log",
        ylim=(0.06, 3.5),
    )
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    for ax in axes[::2]:
        ax.axhline(1, ls="--", lw=1, color=".35")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    fig.savefig(OUT / "controls.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    if "--plot" in sys.argv:
        figure()
    else:
        audit()
