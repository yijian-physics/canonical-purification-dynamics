"""Summaries for the connected and transfer inventories. No controller imports."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from ...adaptive_spatial_siip.crossing import save

ROOT = Path(__file__).resolve().parent
ARMS = ("lift", "correction", "fit", "combined", "ranked")
NAMES = ("V2", "Correction", "Fit", "Combined", "Ranked")
LIMIT = 0.01
GUARD = 2.0e-6


def read(root):
    with gzip.open(root / "scores.csv.gz", "rt") as f:
        scores = list(csv.DictReader(f))
    with (root / "totals.csv").open() as f:
        totals = list(csv.DictReader(f))
    return scores, totals


def table(scores, totals, root):
    coverage = []
    for arm in ARMS:
        own = [r for r in scores if r["arm"] == arm and r["method"] == "own"]
        assert len(own) == 184
        groups = dict(
            all=own,
            low_probe=[r for r in own if float(r["loss4"]) <= 1.0e-4],
            interacting=[r for r in own if float(r["V"]) > 0],
            late=[r for r in own if float(r["t"]) >= 0.2],
            n5=[r for r in own if r["n"] == "5"],
            n7=[r for r in own if r["n"] == "7"],
        )
        if arm != "ranked":
            groups.update(
                low_trajectory4=[r for r in own if float(r["max_loss4"]) <= 1.0e-4],
                low_trajectory=[r for r in own if float(r["max_loss"]) <= 1.0e-4],
            )
        for group, items in groups.items():
            coverage.append(
                dict(
                    arm=arm,
                    group=group,
                    count=len(items),
                    passed=sum(r["status"] == "pass" for r in items),
                    **{"first_" + k: sum(r["first"] == k for r in items) for k in "ABP"},
                    **{
                        k: max(float(r[k]) for r in items)
                        for k in ("A_peak", "B_peak", "P_peak", "peak", "rss", "stored", "work")
                    },
                    depth=max((int(r["depth"]) for r in items if r["depth"]), default=""),
                    matched_s=sum(
                        float(r["seconds"])
                        for r in totals
                        if r["method"] == "own" and r["arm"] == arm
                    )
                    if group == "all"
                    else "",
                    observer_s=sum(
                        float(r["observer_s"])
                        for r in totals
                        if r["method"] == "own" and r["arm"] == arm
                    )
                    if group == "all"
                    else "",
                )
            )
    save(root / "coverage.csv", coverage)
    shared = []
    for producer, method in sorted(set((r["producer"], r["method"]) for r in scores)):
        items = [r for r in scores if r["producer"] == producer and r["method"] == method]
        assert len(items) == 184
        shared.append(
            dict(
                producer=producer,
                arm=items[0]["arm"],
                method=method,
                count=len(items),
                off_domain=sum(r["off_domain"] == "True" for r in items),
                intended=sum(float(r["P_final"]) + GUARD < LIMIT for r in items),
                incremental=sum(float(r["incremental"]) + GUARD < LIMIT for r in items),
                incremental_peak=sum(float(r["inc_peak"]) < LIMIT for r in items),
                max_skew=max(float(r["skew"]) for r in items),
                max_inc_gap=max(float(r["inc_gap"]) for r in items),
            )
        )
    save(root / "transfer.csv", shared)
    return coverage, shared


def figure(root, coverage, shared):
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(
        1, 2, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1.45, 1]}, layout="constrained"
    )
    data = [r for r in coverage if r["group"] == "all"]
    pos = np.arange(len(data))
    left = 0
    for key, color, title in zip(
        ("passed", "first_A", "first_B", "first_P"),
        ("#168777", "#834363", "#DA7637", "#5273B8"),
        ("Pass", "Spin", "Bath", "Probe"),
    ):
        values = np.array([r[key] for r in data])
        bars = a.barh(pos, values, left=left, color=color, label=title, height=0.65)
        a.bar_label(
            bars,
            labels=[str(v) if v >= 10 else "" for v in values],
            color="white",
            fontsize=9,
            label_type="center",
        )
        left = left + values
    a.set_yticks(pos, NAMES)
    a.invert_yaxis()
    a.set_xlim(0, 184)
    a.set_xticks([0, 46, 92, 138, 184])
    a.set_xlabel("Branches per arm")
    a.set_title("First missed checkpoint", loc="left", fontweight="bold", fontsize=11)
    a.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.10), frameon=False, fontsize=8)
    cold = [r for r in shared if r["producer"] == "ranked"]
    for j, entry in enumerate(cold):
        name = NAMES[ARMS.index(entry["arm"])]
        b.barh(j, entry["intended"], height=0.45, color="#168777")
        b.plot(entry["incremental"], j, "D", color="#192438", ms=5)
        b.text(7, j, str(entry["intended"]), color="white", va="center")
        entry["name"] = name
    b.set_xlim(0, 190)
    b.set_xticks([0, 46, 92, 138, 184])
    b.set_yticks(np.arange(len(cold)), [r["name"] for r in cold])
    b.set_title("Final probes on ranked inputs", loc="left", fontweight="bold", fontsize=11)
    b.set_xlabel("Endpoints within 1%")
    b.plot([], [], color="#168777", linewidth=7, label="Intended")
    b.plot([], [], "D", color="#192438", label="Submitted density", ms=5)
    b.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.10), frameon=False, fontsize=8)
    for ax in (a, b):
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.savefig(root / "branches.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    root = p.parse_args().root
    figure(root, *table(*read(root), root))
