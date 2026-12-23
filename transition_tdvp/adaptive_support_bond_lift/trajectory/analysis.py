"""Summaries use each shared spin once. Observer diagnostics never enter the controller."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from . import campaign as c
from . import audit as a
from .audit import save


def label(r):
    return r["n"], r["V"], r["t"], r["p"]


def groups(own):
    paths = {label(r): r for r in own if r["arm"] == "46"}
    return {
        "all": lambda r: True,
        "n5": lambda r: r["n"] == 5,
        "n7": lambda r: r["n"] == 7,
        "interacting": lambda r: r["V"] > 0,
        "low_probe": lambda r: paths[label(r)]["loss4"] <= 1e-4,
        "high_probe": lambda r: paths[label(r)]["loss4"] >= 0.1,
        "low_path": lambda r: paths[label(r)]["max_loss4"] <= 1e-4,
        "low_selected_path": lambda r: r["max_loss"] != "" and r["max_loss"] <= 1e-4,
        "controls": lambda r: (r["n"], r["V"]) == c.CASES[c.CONTROL_CASE] and r["t"] <= 0.2,
    }


def total(rows, arm, group):
    current = Counter(r["first"] for r in rows)
    ok = [r for r in rows if r["status"] == "pass"]
    return dict(
        arm=arm,
        group=group,
        count=len(rows),
        passed=len(ok),
        common_pass=sum(r["common_peak"] < a.LIMIT for r in rows),
        **{"first_" + k: current[k] for k in ("A", "B", "P")},
        **{
            k: max(r[k] for r in rows)
            for k in (
                "A_peak",
                "B_peak",
                "P_peak",
                "peak",
                "rss",
                "stored",
                "work",
                "depth",
                "split_rank",
                "exterior_rank",
                "cut_max",
            )
        },
        strict32=sum(r["stored"] <= 32 for r in ok),
        strict128=sum(r["stored"] <= 128 for r in ok),
        median_peak=np.median([r["peak"] for r in rows]),
        median_probe_s=np.median([r["probe"] for r in rows]),
        shared_s=(
            sum(r["B"] + r["probe"] for r in rows)
            + sum(
                max(r["A"] for r in rows if label(r)[:2] == case)
                for case in set(label(r)[:2] for r in rows)
            )
        )
        if group in ("controls", "all")
        else "",
    )


def coverage(scores):
    own = [r for r in scores if r["method"] == "own"]
    for group, select in groups(own).items():
        arms = (*c.PRIMARY, *c.CONTROLS) if group == "controls" else c.PRIMARY
        for arm in arms:
            rows = [r for r in own if r["arm"] == arm and select(r)]
            if rows:
                yield total(rows, arm, group)


def transfer(scores):
    for key in sorted(
        set((r["producer"], r["arm"], r["method"]) for r in scores if r["producer"] in c.PRIMARY)
    ):
        rows = [r for r in scores if (r["producer"], r["arm"], r["method"]) == key]
        assert len(rows) == 184
        assert len(set(label(r) for r in rows)) == 184
        input_ok = sum(r["input_error"] + a.GUARD < a.LIMIT for r in rows)
        inc = [r for r in rows if r["inc_peak"] < a.LIMIT]
        ok = [r for r in rows if r["P_peak"] < a.LIMIT]
        yield dict(
            producer=key[0],
            arm=key[1],
            method=key[2],
            count=len(rows),
            off_domain=sum(r["off_domain"] for r in rows),
            input_ok=input_ok,
            intended=len(ok),
            incremental=len(inc),
            target_strict32=sum(r["P_stored"] <= 32 for r in ok),
            incremental_strict32=sum(r["P_stored"] <= 32 for r in inc),
            incremental_strict128=sum(r["P_stored"] <= 128 for r in inc),
            input_rank=max(r["P_input_rank"] for r in rows),
            stored=max(r["P_stored"] for r in rows),
            split_rank=max(r["P_split_rank"] for r in rows),
            exterior_rank=max(r["P_exterior_rank"] for r in rows),
            max_skew=max(r["skew"] for r in rows),
            max_inc_gap=max(r["inc_gap"] for r in rows),
            median_probe_s=np.median([r["probe"] for r in rows]),
        )


def summarize(arm, phase, rows):
    mix = [r for r in rows if r["op"] == "mix"]
    trials = [t for r in mix for t in r["meta"].get("trials", [])]
    cuts = [z for r in rows for z in r["meta"].get("cuts", [])]
    return dict(
        arm=arm,
        phase=phase,
        gates=len(rows),
        mix=len(mix),
        wide=sum(r["w"] == 6 for r in mix),
        halo=sum(r["picked"] > r["w"] for r in mix),
        queries=sum(len(r["queries"]) for r in mix),
        proposals=len(trials) or len(mix),
        retries=sum(len(r["meta"].get("trials", [1])) > 1 for r in mix),
        rejected=sum(not t["selected"] for t in trials),
        rejected_s=sum(t["seconds"] for t in trials if not t["selected"]),
        gate_fit_wide_despite_best4=sum(r["w"] > 4 and r["best4"] + a.GUARD < a.LIMIT for r in mix),
        gate_fit_narrow_despite_best4=sum(
            r["w"] == 4 and r["best4"] - a.GUARD >= a.LIMIT for r in mix
        ),
        narrow_failed_action=sum(r["w"] == 4 and r["actual"] - a.GUARD >= a.LIMIT for r in mix),
        wide_rescue_best4=sum(
            r["w"] > 4 and r["actual"] + a.GUARD < a.LIMIT and r["best4"] - a.GUARD >= a.LIMIT
            for r in mix
        ),
        ranked_up=sum(r["split_rank"] > 32 for r in rows),
        cuts=len(cuts) if cuts else "",
        cuts_gt32=sum(z["rank"] > 32 for z in cuts) if cuts else "",
        svd_retry=sum(z["retry"] for z in cuts) + sum(t.get("svd_retry", 0) for t in trials)
        if trials
        else "",
        max_depth=max(r["depth"] for r in rows),
        max_age=max(r["feedback"]["age"] for r in mix),
        reach=max(r["feedback"]["hi"] - r["feedback"]["lo"] for r in mix),
        actual_fails=sum(r["actual"] - a.GUARD >= a.LIMIT for r in mix),
        support_fail4=sum(r["best4"] - a.GUARD >= a.LIMIT for r in mix),
        support_fail=sum(r["best"] - a.GUARD >= a.LIMIT for r in mix),
        fit_fails=sum(
            r["actual"] - a.GUARD >= a.LIMIT and r["best"] + a.GUARD < a.LIMIT for r in mix
        ),
        low4=sum(r["loss4"] <= 1e-4 for r in mix),
        low=sum(r["loss"] <= 1e-4 for r in mix),
        **{
            "max_" + k: max(r[k] for r in rows)
            for k in (
                "bond",
                "work_rank",
                "split_rank",
                "exterior_rank",
                "before_cut",
                "error",
                "pre_incremental",
                "incremental",
                "displacement",
            )
        },
        seconds=sum(r["seconds"] for r in rows),
    )


def factors(data):
    for arm in ("46", "joint", *c.CONTROLS):
        phases = {k: [] for k in ("A", "B", "P")}
        for i in range(8) if arm in c.PRIMARY else (c.CONTROL_CASE,):
            job = a.read(data, i, arm, "own")
            phases["A"].extend(r for r in job["A"] if "defect" in r)
            for b in job["branches"]:
                phases["B"].extend(r for r in b["B"] if "defect" in r)
                phases["P"].extend(b["probe"]["P"])
        for phase, rows in phases.items():
            yield summarize(arm, phase, rows)


def timeline(data):
    for i, (n, v) in enumerate(c.CASES):
        for arm in ("46", "joint"):
            rows = a.read(data, i, arm, "own")["A"]
            for anchor in rows[1:]:
                if anchor["op"] != "A":
                    continue
                seq = [r for r in rows if r["t"] == anchor["t"] and "defect" in r]
                mix = [r for r in seq if r["op"] == "mix"]
                yield dict(
                    n=n,
                    V=v,
                    arm=arm,
                    t=anchor["t"],
                    end=anchor["error"],
                    split=anchor["split"],
                    stored=anchor["bond"],
                    split_rank=max(r["split_rank"] for r in seq),
                    cut_peak=max(r["displacement"] for r in seq),
                    prefix=max(r["error"] for r in seq),
                    motion=max(r["motion"] for r in mix),
                    sum_L4=sum(max(0, r["loss4"]) for r in mix),
                    sum_L=sum(max(0, r["loss"]) for r in mix),
                    loss4=max(r["loss4"] for r in mix),
                    loss=max(r["loss"] for r in mix),
                    mix=len(mix),
                    wide=sum(r["w"] == 6 for r in mix),
                    proposals=sum(len(r["meta"].get("trials", [1])) for r in mix),
                    elapsed=anchor["elapsed"],
                )


def plot(path, series):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(8.4, 5.9),
        sharex=True,
        gridspec_kw=dict(height_ratios=[2, 1, 1]),
        layout="constrained",
    )
    for ax in axes:
        ax.grid(axis="y", alpha=0.21)
        ax.spines[["top", "right"]].set_visible(False)
    ax, aw, ar = axes
    teal = "#007774"
    ink = "#344d76"
    brown = "#a4522c"
    for arm, col, name in (("46", ink, "Current"), ("joint", teal, "Joint")):
        seq = [r for r in series if r["n"] == 7 and r["V"] == 4 and r["arm"] == arm]
        t = [r["t"] for r in seq]
        ax.plot(t, [100 * r["end"] for r in seq], color=col, lw=2, label=name)
        if arm == "joint":
            ax.plot(t, [100 * r["split"] for r in seq], ":", color=brown, label="Splitting only")
            ax.plot(
                t,
                [100 * r["prefix"] for r in seq],
                "--",
                color=teal,
                lw=1.2,
                label="Joint split prefixes",
            )
            aw.step(t, [r["wide"] for r in seq], where="post", color=col, lw=2)
            aw.set_ylim(-0.25, 6.25)
            aw.set_yticks([0, 2, 4, 6])
        ar.step(t, [r["split_rank"] for r in seq], where="post", lw=2, color=col, label=name)
    ar.set_ylim(0, 68)
    ar.set_yticks([0, 16, 32, 48, 64])
    ar.set_xlim(0, 2.01)
    ar.set_xticks(np.linspace(0, 2, 9))
    ax.axhline(1, color="#303030", lw=0.8, ls="--", label="1%")
    ax.set_yscale("log")
    ax.set_ylabel("Root error (%)")
    ax.legend(loc="lower right", frameon=True, ncol=2, fontsize=9)
    ax.set_title("Spin history at N = 7, V = 4", loc="left", fontsize=14, weight="bold")
    aw.set_ylabel("Six-site gates\nper step")
    ar.set_ylabel("Largest new\nsplit rank")
    ar.set_xlabel("Physical time")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def run(data=c.OUT):
    out = data.parent
    scores = a.audit(data)
    save(out / "coverage.csv", list(coverage(scores)))
    save(out / "transfer.csv", list(transfer(scores)))
    save(out / "factors.csv", list(factors(data)))
    history = list(timeline(data))
    save(out / "spin.csv", history)
    plot(out / "spin.png", history)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=c.OUT)
    run(p.parse_args().data)
