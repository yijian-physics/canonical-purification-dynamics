"""Recreate the transition figure and audit the numeric outputs."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .reference import TC
from .transition_checks import CHECK

OUT = Path(__file__).parent / "transition_data"


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def subset(rows, **match):
    return [r for r in rows if all(float(r[k]) == v for k, v in match.items())]


def nums(rows, field):
    return np.asarray([float(x[field]) for x in rows])


def audit():
    points, checks = read("points"), read("checks")
    assert len(points) == 306 and len(checks) == 192
    for n in (5, 7, 9):
        for v in (0.0, 0.5):
            for bath in (0, 1):
                p = subset(points, n=n, V=v, bath=bath)
                ts = nums(p, "time")
                assert set(CHECK).issubset(ts) and np.all(np.diff(ts) > 0)
                assert max(nums(p, "square_error")) < 1.0e-11
                assert min(nums(p, "commutator_2site")) > 1.0
                assert max(nums(p, "coherence")) > 0.1
                if bath:
                    (critical,) = subset(p, time=TC)
                    assert abs(float(critical["corr"]) - 1.0) < 1.0e-11
                    assert float(critical["cmi"]) > TC - 1.0e-11
                    if not v:
                        assert abs(float(critical["cmi"]) - TC) < 1.0e-11
                if not v:
                    assert max(nums(p, "corr_error")) < 2.0e-6
                    assert max(nums(p, "rank_suff")) <= 4
            if n == 5:
                assert len([c for c in subset(checks, V=v) if c["check"] == "joint"]) == len(CHECK)
            if v:
                for tol in (3.0e-10, 3.0e-13):
                    comp = [c for c in subset(checks, V=v, n=n) if c["check"] == f"DOP853_{tol:g}"]
                    assert len(comp) == 2 * len(CHECK)
    for row in (
        checks
        + points
        + read("length")
        + read("late")
        + read("corrN")
        + read("decay")
        + read("rates")
    ):
        assert all(np.isfinite(float(val)) for key, val in row.items() if val and key != "check")
    assert max(nums(checks, "root_error")) < 2.0e-6
    assert len(read("decay")) == 28
    fits = read("fits")
    assert len(fits) == 8
    assert max(abs(nums(subset(fits, lo=1.0e-6), "power") - 2)) < 3e-5
    print("Transition tables verified", len(points), "physical points,", len(checks), "comparisons")


def plot():
    blue, red, green = "#13698a", "#ce512d", "#55914b"
    colors = [green, blue, red]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlepad": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#173445",
            "text.color": "#173445",
            "axes.edgecolor": "#8e9aa1",
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(12.3, 6.85), constrained_layout=True)
    late = read("late")
    ax = axes[0, 0]
    ax.semilogy(nums(late, "t"), nums(late, "xi"), "o", color=blue, ms=4, label="Dimer root")
    ax.semilogy(nums(late, "t"), nums(late, "leading"), "--", color=red, label=r"$2\,e^{0.6t}$")
    ax.set(title=r"A    Spin only, $V=0$", ylabel=r"Markov length $\xi_M$", xlabel="Time $t$")
    ax.legend()
    length = read("length")
    for i, field in enumerate(["xi", "compensated"]):
        ax = axes[0, i + 1]
        for sign, color, label, marker in [(-1, blue, "Before", "o"), (1, red, "After", "s")]:
            data = subset(length, side=sign)
            ax.plot(
                nums(data, "offset"),
                nums(data, field),
                label=label,
                color=color,
                marker=marker,
                markevery=6,
                ms=3.7,
            )
        if i == 0:
            ax.set(yscale="log", title=r"B    Local baths, $V=0$", ylabel=r"$\xi_M$")
        else:
            ax.axhline(5.09768, color="#78848c", linestyle=":", zorder=-1)
            ax.set(title="B    Compensated divergence", ylabel=r"$\xi_M (t-t_c)^2$")
        ax.set(xscale="log", xlabel=r"Distance to crossing $|t-t_c|$")
        ax.legend()
    points = read("points")
    for ax, (v, bath) in zip(axes[1], [(0.5, 0), (0.0, 1), (0.5, 1)]):
        for n, color in zip([5, 7, 9], colors):
            data = subset(points, n=n, V=v, bath=bath)
            ax.plot(
                nums(data, "time"), nums(data, "cmi"), ".-", ms=4, label=f"$N={n}$", color=color
            )
        ax.axhline(TC, color="#626b74", ls=":", lw=1)
        if bath:
            ax.axvline(TC, color="#626b74", ls=":", lw=1, zorder=-1)
        title = "B    Local baths" if bath else "A    Spin only"
        ax.set(
            title=title + rf", $V={v:g}$",
            xlabel="Time $t$",
            ylim=(-0.02, 0.75),
            xlim=(0, 2 if bath else 8),
        )
        if ax == axes[1, 0]:
            ax.set_ylabel(r"Physical $I_N$ (nats)")
            ax.legend(loc="lower right")
        ax.text(0.017, 0.915, r"$\ln 2$", ha="left", va="top", transform=ax.transAxes)
    for ax in axes.flat:
        ax.grid(visible=True, axis="y", color="#e1e6e9")
        ax.set_axisbelow(True)
    fig.savefig(OUT / "transition.png", dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    audit()
    plot()
