"""Build matched fixed-size/bond plots and tables from frozen root-only runs."""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).parent
RESULTS = BASE / "results"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        columns = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def controls():
    table = []
    for path in sorted((RESULTS / "control").glob("*.json")):
        case = json.loads(path.read_text())
        n, cap = case["n"], case["cap"]
        if cap < 4 ** (n // 2) and case.get("projector_revision") != 2:
            raise ValueError(f"Unverified reduced-chart projector in {path.name}")
        common = {
            key: case[key]
            for key in (
                "model",
                "n",
                "cap",
                "mesh",
                "opening",
                "cutoff",
                "requested",
                "reached",
                "status",
                "steps",
                "evolution_seconds",
                "scoring_seconds",
            )
        }
        points = case["records"]
        highest = max(points, key=lambda row: row["signed"])
        early = max(row["signed"] for row in points if row["t"] <= 0.125)
        table.append(
            dict(
                file=path.name,
                scheme=case.get("scheme", "midpoint"),
                saturated=cap >= 4 ** (n // 2),
                **common,
                early_peak=early,
                observed_peak=highest["signed"],
                peak_time=highest["t"],
                reached_signed=points[-1]["signed"],
                maximum_negative=max(r["negative"] for r in points),
                **{
                    f"at_{t:g}": next(
                        (p["signed"] for p in points if p["t"] == t), None
                    )
                    for t in (0.01, 0.1, 0.5, 1, 2, 8, 16, 32, 64)
                },
            )
        )
    write_csv(RESULTS / "control_summary.csv", table)


def matched():
    table = []
    pump = {}
    for path in sorted(
        (RESULTS / "pump").glob("n*_chi8_k6_ds0.09_open0.001_t16_exact*.json")
    ):
        trial = json.loads(path.read_text())
        if (
            trial["case"].get("dark", False)
            or trial["case"].get("trust") is not None
            or trial["case"].get("max_dt") is not None
        ):
            continue
        n = trial["case"]["n"]
        if n not in pump or trial["reached"] > pump[n][1]["reached"]:
            pump[n] = (path, trial)
    for n, (path, trial) in pump.items():
        for record in trial["events"]:
            table.append(
                dict(
                    model="pump",
                    n=n,
                    cap=8,
                    t=record["t"],
                    steps=record["steps"],
                    lower=record["signed_lower"],
                    upper=record["signed_upper"],
                    direct=record["signed_actual"],
                    source=path.name,
                )
            )
    for record in read_csv(RESULTS / "spin" / "connected_scaling.csv"):
        target = 32.0 if int(record["n"]) == 2 else 8.0
        target_name = str(target).replace(".", "p")
        if (
            int(record["cap"]) == 4
            and float(record["mesh"]) == 1
            and float(record["target"]) == target
            and float(record["t"]) <= 8.0
            and float(record["shift"]) == 0.005
            and float(record["rtol"]) == 0.0001
            and int(record["order"]) == 3
            and int(record["integrator_order"]) == 2
            and int(record["maxiter"]) == 24
            and record["plateau"] == "False"
            and record["file"]
            == f"tn_{record['n']}_4_1p0_{target_name}_0p005_0p0001_0p0009765625_3.json.gz"
        ):
            table.append(
                dict(
                    model="s120",
                    n=int(record["n"]),
                    cap=4,
                    t=float(record["t"]),
                    steps=int(record["steps"]),
                    lower=float(record["signed_lower"]),
                    upper=float(record["signed_upper"]),
                    direct=float(record["signed_actual"])
                    if record["signed_actual"]
                    else None,
                    source=record["file"],
                )
            )
    table.sort(key=lambda r: (r["model"], r["n"], r["t"]))
    labels = [(r["model"], r["n"], r["t"]) for r in table]
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate matched settings")
    write_csv(RESULTS / "matched_connected.csv", table)
    return table


def figures(table):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), constrained_layout=True)
    colors = plt.get_cmap("viridis")
    for k, (model, cap) in enumerate((("pump", 8), ("s120", 4))):
        data = [r for r in table if r["model"] == model and r["t"] > 0]
        sizes = sorted({r["n"] for r in data})
        visible = [
            n
            for n in sizes
            if n in ((4, 8, 16, 32) if model == "pump" else (2, 4, 6, 8, 10))
        ]
        top, bottom = axes[:, k]
        for index, n in enumerate(visible):
            rows = [r for r in data if r["n"] == n and r["upper"] > 1e-10]
            clock = [r["t"] for r in rows]
            lower = np.asarray([r["lower"] for r in rows])
            upper = np.asarray([r["upper"] for r in rows])
            color = colors(0.12 + 0.72 * index / max(len(visible) - 1, 1))
            top.loglog(clock, upper, "o-", color=color, ms=3, label=f"N = {n}")
            top.fill_between(
                clock, np.maximum(lower, 1e-12), upper, color=color, alpha=0.2
            )
        times = (0.1, 1.0, 8.0, 16.0) if model == "pump" else (1 / 256, 0.125, 1.0, 8.0)
        for t, color, marker in zip(
            times, ("#c36330", "#b58917", "#24796e", "#423c78"), ("o", "v", "s", "^")
        ):
            rows = [r for r in data if r["t"] == t]
            n = [r["n"] for r in rows]
            upper = [r["upper"] for r in rows]
            lower = [r["lower"] for r in rows]
            bottom.semilogy(
                n, upper, marker + "-", color=color, ms=4, label=f"t = {t:g}"
            )
            bottom.fill_between(
                n, np.maximum(lower, 1e-12), upper, color=color, alpha=0.2
            )
        top.set(
            title=("Fermion pump" if model == "pump" else "S120")
            + f"  ·  spatial bond {cap}",
            xlabel="Physical time after the vacuum",
            ylabel="Signed-root error",
        )
        bottom.set(xlabel="Physical sites", ylabel="Signed-root error")
        for axis in (top, bottom):
            axis.grid(alpha=0.22)
            axis.legend(fontsize=8, ncol=2)
    fig.savefig(RESULTS / "vacuum_connected_scaling.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    controls()
    figures(matched())
