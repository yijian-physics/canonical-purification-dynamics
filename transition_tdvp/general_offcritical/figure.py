"""Plot stored global signed-root scores for the correlated cluster-chain control."""

from pathlib import Path
import gzip
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for local, marker, color, label in [
        (False, "o", "#396598", "Previous force"),
        (True, "s", "#b84b29", "Local Sylvester estimate"),
    ]:
        cases = []
        for p in (HERE / "results").glob("cluster_*.json.gz"):
            with gzip.open(p, "rt") as f:
                d = json.load(f)
            z = d["summary"]
            if (
                d["config"]["solver"]["rtol"] != 1e-4
                or z["n"] > 256
                or z["T"] != 4
                or z["reached"] != 4
                or ("cluster_local" in p.name) != local
            ):
                continue
            cases.append((z["n"], z["peak"], d))
        cases.sort(key=lambda s: s[0])
        axes[0].plot(
            [s[0] for s in cases],
            [s[1] for s in cases],
            marker=marker,
            color=color,
            label=label,
        )
        d = next(d for n, _, d in cases if n == 256)
        rows = [r for r in d["rows"] if r["accepted"] and r["t"] > 0]
        axes[1].plot(
            [r["t"] for r in rows],
            [r["signed_error"] for r in rows],
            marker=marker,
            markersize=3,
            color=color,
            label=label,
        )
    for ax in axes:
        ax.axhline(0.01, ls="--", color="black", lw=0.9, label="1% target")
        ax.set_yscale("log")
        ax.grid(alpha=0.2)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(
        [8, 16, 32, 64, 128, 256], labels=["8", "16", "32", "64", "128", "256"]
    )
    axes[0].set(
        xlabel="Physical sites",
        ylabel="Maximum signed-root error",
        title="Complete trajectories through t = 4",
    )
    axes[0].legend(fontsize=8)
    axes[1].set(
        xlabel="Physical time",
        ylabel="Signed-root error",
        title="256 sites at the same bond cap of 6",
    )
    fig.savefig(HERE / "cluster_accuracy.png", dpi=180)
    plt.close(fig)
    named_paths()


def named_paths():
    root = HERE / "results"
    panels = [[], [], []]
    for path in sorted(root.rglob("*.json.gz")):
        with gzip.open(path, "rt") as stream:
            d = json.load(stream)
        z = d["summary"]
        if (
            path.name.startswith("ring_n20_")
            and z["horizon"] == 8
            and z["rtol"] == 1e-5
            and z["cap"] == 20
        ):
            panels[0].append(
                (
                    f"α={z['alpha']:g}",
                    [r["t"] for r in d["scores"]],
                    [r["signed"] for r in d["scores"]],
                )
            )
        if (
            (path.name.startswith("pump_word") or path.name.startswith("pump_fast"))
            and z.get("T") == 8
            and z["reached"] == 8
            and z["upper"] < 0.01
            and d["adapter"].get("method") == "minres"
        ):
            rows = [r for r in d["rows"] if r["accepted"]]
            panels[1].append(
                (
                    f"N={z['sites']}",
                    [r["t"] for r in rows],
                    [r["score"]["upper"] for r in rows],
                )
            )
        if (
            path.parent.name == "spin"
            and z["T"] == 8
            and z["passed"]
            and z["unconverged"] == 0
        ):
            rows = [r for r in d["rows"] if r["accepted"]]
            panels[2].append(
                (
                    f"N={z['n']}",
                    [r["t"] for r in rows],
                    [r["score"]["upper"] for r in rows],
                )
            )
    verified_path = root / "spin/full_path_T8.json"
    if verified_path.exists():
        replay = json.loads(verified_path.read_text())
        if replay["summary"]["passed"]:
            rows = [r for r in replay["rows"] if r["accepted"]]
            panels[2].append(
                ("N=16", [r["t"] for r in rows], [r["score"]["upper"] for r in rows])
            )
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True, layout="constrained")
    for ax, title, sets in zip(
        axes,
        ("SWSSB (20 sites)", "Pump with onsite gain", "S120 with onsite dephasing"),
        panels,
    ):
        # Show one passing path per physical case, choosing the tightest upper peak.
        curves = {}
        for label, times, score in sets:
            if label not in curves or max(score) < max(curves[label][1]):
                curves[label] = (times, score)
        for label, (times, score) in sorted(
            curves.items(), key=lambda item: float(item[0].split("=")[1])
        ):
            ax.plot(times[1:], score[1:], label=label)
        ax.axhline(0.01, color="black", linestyle=":", lw=0.9)
        ax.set(
            xlabel="Physical time",
            title=title,
            xscale="log",
            yscale="log",
            ylim=(2e-5, 0.02),
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Global signed-root error or upper bound")
    fig.savefig(HERE / "named_paths.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
