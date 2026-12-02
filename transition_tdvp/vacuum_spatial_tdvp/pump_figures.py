"""Plot independently scored physical pump TDVP accuracy in the transient and tail."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .pump_runs import OUT


def figure():
    runs = [json.loads(p.read_text()) for p in OUT.glob("n*.json")]
    chosen = {}
    for r in runs:
        c = r["case"]
        if not (
            c.get("exact")
            and not c.get("dark")
            and c["cap"] == 8
            and c["correction"] == 6
            and c["ds"] == 0.09
            and c["stop"] == 16
        ):
            continue
        n = c["n"]
        if n not in chosen or r["reached"] > chosen[n]["reached"]:
            chosen[n] = r
    fig, panels = plt.subplots(2, 2, figsize=(10.0, 7.8), constrained_layout=True)
    ax = panels.ravel()
    for n, r in sorted(chosen.items()):
        rows = [v for v in r["events"] if v["t"] > 0]
        ax[0].loglog(
            [v["t"] for v in rows],
            [v["signed_upper"] for v in rows],
            marker=".",
            label=f"N={n}",
        )
    ax[0].set(
        title="Fixed bond 8, six MINRES iterations",
        xlabel="physical time",
        ylabel="signed-root error (upper endpoint)",
    )
    for t in (0.001, 0.01, 0.1, 1.0, 16.0):
        data = [
            (n, v)
            for n, r in sorted(chosen.items())
            for v in r["events"]
            if v["t"] == t
        ]
        if data:
            ax[1].semilogy(
                [n for n, v in data],
                [v["signed_upper"] for n, v in data],
                marker="o",
                ms=3,
                label=f"t={t:g}",
            )
    dark_rows = sorted(
        (run["case"]["n"], run["events"][-1]["signed_upper"])
        for run in runs
        if run["case"].get("dark")
        and run["case"]["cap"] == 8
        and run["case"]["correction"] == 6
        and run["reached"] == 16
    )
    if dark_rows:
        ax[1].semilogy(
            [n for n, _ in dark_rows],
            [e for _, e in dark_rows],
            "^--",
            color="#292929",
            ms=4,
            label="t=16, dark support",
        )
    ax[1].set(
        title="Matched size dependence",
        xlabel="physical sites",
        ylabel="signed-root error (upper endpoint)",
    )
    for r in runs:
        c = r["case"]
        if c["n"] != 4 or c["cap"] != 16 or c["stop"] != 64 or c["ds"] != 0.09:
            continue
        if c.get("trust") and c.get("max_dt"):
            continue
        lbl = (
            "trust radius 0.25"
            if c.get("trust")
            else ("physical step ≤ 0.4" if c.get("max_dt") else "unguarded")
        )
        rows = [v for v in r["events"] if v["t"] >= 1.0]
        ax[2].loglog(
            [v["t"] for v in rows],
            [v["signed_upper"] for v in rows],
            marker="o",
            ms=3,
            label=lbl,
        )
    ax[2].set(
        title="Late instability and stabilization, N=4",
        xlabel="physical time",
        ylabel="signed-root error",
    )
    for r in sorted(runs, key=lambda run: run["case"]["n"]):
        c = r["case"]
        if not (
            c.get("dark")
            and c["cap"] == 8
            and c["correction"] == 2
            and c["ds"] == 0.18
            and c.get("trust") == 0.1
            and c["stop"] == c["n"] ** 2
        ):
            continue
        rows = [v for v in r["events"] if v["t"] > 0]
        ax[3].loglog(
            [v["t"] / c["stop"] for v in rows],
            [v["signed_upper"] for v in rows],
            ".-",
            label=f"N={c['n']}",
        )
    ax[3].set(
        title="Common prescription through diffusion time",
        xlabel=r"physical time $t/N^2$",
        ylabel="signed-root error (upper endpoint)",
    )
    for a in ax:
        a.grid(alpha=0.22)
        a.legend(fontsize=8)
    fig.savefig(OUT / "physical_pump_scaling.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    figure()
