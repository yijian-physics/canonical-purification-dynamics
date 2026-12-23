"""Unique-prefix statistics, transfer scores and matched physical-time plots."""

import argparse
from pathlib import Path
import numpy as np
from . import campaign as c
from . import audit as a
from ...adaptive_support_bond_lift.trajectory import analysis as previous
from .audit import save, ACTIVE
from ...adaptive_support_bond_lift.trajectory.analysis import label, total


def groups(own):
    paths = {label(r): r for r in own if r["arm"] == "adaptive"}
    return dict(
        all=lambda r: True,
        n5=lambda r: r["n"] == 5,
        n7=lambda r: r["n"] == 7,
        interacting=lambda r: r["V"] > 0,
        low_probe=lambda r: paths[label(r)]["loss4"] <= 1e-4,
        high_probe=lambda r: paths[label(r)]["loss4"] >= 0.1,
        low_path=lambda r: paths[label(r)]["max_loss4"] <= 1e-4,
        high_path=lambda r: paths[label(r)]["max_loss4"] >= 0.1,
        high_selected_path=lambda r: r["max_loss"] != "" and r["max_loss"] >= 0.1,
        low_selected_path=lambda r: r["max_loss"] != "" and r["max_loss"] <= 1e-4,
        controls=lambda r: label(r)[:2] == c.CASES[c.CONTROL_CASE],
    )


def coverage(scores):
    own = [r for r in scores if r["method"] == "own"]
    for group, select in groups(own).items():
        for arm in (*ACTIVE, *c.CONTROLS) if group == "controls" else ACTIVE:
            rows = [r for r in own if r["arm"] == arm and select(r)]
            if not rows and group.endswith("_selected_path") and arm == "ranked":
                continue
            if not rows:
                yield dict(arm=arm, group=group, count=0, passed=0, common_pass=0)
            else:
                row = total(rows, arm, group)
                row["common_pass"] = sum(
                    r["common_peak"] < a.LIMIT and r["status"] != "budget" for r in rows
                )
                yield row


def transfer(scores):
    for key in sorted(
        set((r["producer"], r["arm"], r["method"]) for r in scores if r["producer"] in c.PRIMARY)
    ):
        rows = [r for r in scores if (r["producer"], r["arm"], r["method"]) == key]
        assert len(rows) == 184
        assert len(set(label(r) for r in rows)) == 184
        input_ok = sum(r["input_error"] + a.GUARD < a.LIMIT for r in rows)
        inc = [r for r in rows if r["inc_peak"] < a.LIMIT and r["status"] != "budget"]
        ok = [r for r in rows if r["P_peak"] < a.LIMIT and r["status"] != "budget"]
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


def factors(data):
    for arm in (*ACTIVE[1:], *c.CONTROLS):
        stages = {k: [] for k in ("A", "B", "P")}
        for i in range(len(c.CASES)) if arm in ACTIVE else (c.CONTROL_CASE,):
            job = a.read(data, i, arm, "own")
            stages["A"].extend(r for r in job["A"] if "defect" in r)
            for item in job["branches"]:
                stages["B"].extend(r for r in item["B"] if "defect" in r)
                stages["P"].extend(item["probe"]["P"])
        for stage, gates in stages.items():
            row = previous.summarize(arm, stage, gates)
            mix = [r for r in gates if "queries" in r]
            row.update(
                accepted=sum(r["feedback"]["accepted"] for r in mix),
                peak_memory=max(r["feedback"]["bytes"] for r in mix),
                peak_saved=max(r["feedback"].get("saved", 0.0) for r in mix),
                peak_discarded=max(r["feedback"].get("remainder", 0.0) for r in mix),
                internal=sum(r["feedback"].get("internal", False) for r in mix),
                prior_used=sum(r["feedback"].get("prior", 0.0) > 1e-12 for r in mix),
                response=sum(any(q.get("response") for q in r["queries"]) for r in mix),
                max_defect=max(r["defect"] for r in gates),
                peak_workspace_bytes=max(r["bill"]["estimated_peak"] for r in gates),
                rss_action=np.linalg.norm([r["actual"] for r in mix]),
                mean_action=np.mean([r["actual"] for r in mix]),
                maximum_action=max(r["actual"] for r in mix),
                sum_displacement=sum(r["displacement"] for r in gates),
            )
            yield row


def timeline(data):
    for i, (n, v) in enumerate(c.CASES):
        for arm in (*ACTIVE[1:], *c.CONTROLS) if i == c.CONTROL_CASE else ACTIVE[1:]:
            records = a.read(data, i, arm, "own")["A"]
            acc = []
            for anchor in records[1:]:
                if anchor["op"] != "A":
                    acc.append(anchor)
                    continue
                mix = [r for r in acc if "queries" in r]
                yield dict(
                    n=n,
                    V=v,
                    arm=arm,
                    t=anchor["t"],
                    end=anchor["error"],
                    splitting=anchor["split"],
                    stored=anchor["bond"],
                    split_rank=max(r["split_rank"] for r in acc),
                    cut_peak=max(r["displacement"] for r in acc),
                    prefix=max(r["error"] for r in acc),
                    max_action=max(r["actual"] for r in mix),
                    rss_action=np.linalg.norm([r["actual"] for r in mix]),
                    sum_L4=sum(max(0, r["loss4"]) for r in mix),
                    sum_L=sum(max(0, r["loss"]) for r in mix),
                    loss4=max(r["loss4"] for r in mix),
                    loss=max(r["loss"] for r in mix),
                    mix=len(mix),
                    wide=sum(r["w"] == 6 for r in mix),
                    corrections=sum(r["feedback"]["accepted"] for r in mix),
                    elapsed=anchor["elapsed"],
                )
                acc = []


def compare(scores):
    own = {(label(r), r["arm"]): r for r in scores if r["method"] == "own"}
    for key in sorted(k for k, arm in own if arm == "adaptive"):
        rows = {arm: own[key, arm] for arm in ACTIVE}
        n, v, t, p = key
        yield dict(
            n=n,
            V=v,
            t=t,
            p=p,
            **{arm: r["peak"] for arm, r in rows.items()},
            new_minus_published=rows["joint"]["peak"] - rows["adaptive"]["peak"],
            new_minus_predictor=rows["joint"]["peak"] - rows["predict"]["peak"],
            interaction=rows["joint"]["peak"]
            + rows["adaptive"]["peak"]
            - rows["predict"]["peak"]
            - rows["drift"]["peak"],
            **{arm + "_probe": r["P_final"] for arm, r in rows.items()},
        )


def plot(path, records, scores):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.45), layout="constrained")
    teal, ink, blue, orange, gray = "#047367", "#263d51", "#3859ac", "#b34f1f", "#90a0ad"
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    x, y = axs
    x.set_title("A    Spin error at N = 7, V = 4", loc="left", weight="bold")
    y.set_title("B    Coverage at common solver limits", loc="left", weight="bold")
    for arm, col, name, line in (
        ("ranked", ink, "Ranked", "-"),
        ("adaptive", orange, "Adaptive", "-"),
        ("drift", gray, "Drift only", "--"),
        ("predict", blue, "Predictor only", "-."),
        ("joint", teal, "Joint", "-"),
    ):
        if arm != "ranked":
            points = [r for r in records if (r["n"], r["V"], r["arm"]) == (7, 4.0, arm)]
            x.plot(
                [r["t"] for r in points],
                [100 * r["end"] for r in points],
                label=name,
                color=col,
                ls=line,
                lw=2,
            )
        vals = sorted(
            r["standalone"]
            for r in scores
            if r["arm"] == arm and r["method"] == "own" and r["status"] == "pass"
        )
        y.step(
            [0.001, *vals, 250.0],
            np.r_[0, np.arange(1, len(vals) + 1), len(vals)],
            where="post",
            label=name,
            color=col,
            ls=line,
            lw=2,
        )
    x.set_yscale("log")
    x.set_ylim(0.01, 15)
    x.set_xlim(0.0, 2.0)
    x.axhline(1.0, color=ink, lw=1, ls=":")
    x.set_xlabel("Physical time")
    x.set_ylabel("Signed error vs continuous root (%)")
    x.legend(frameon=False, fontsize=9, loc="lower right")
    y.set_xlabel("Per-branch solver allowance (s)")
    y.set_ylabel("Successful branches out of 184")
    y.set_xscale("log")
    y.set_xlim(0.001, 100.0)
    y.set_ylim(0, 190)
    y.set_yticks([0, 40, 80, 120, 160, 184])
    y.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def run(data=c.OUT):
    out = data.parent
    scores = a.audit(data, write=True)
    save(out / "coverage.csv", list(coverage(scores)))
    save(out / "transfer.csv", list(transfer(scores)))
    save(out / "factors.csv", list(factors(data)))
    save(out / "paired.csv", list(compare(scores)))
    history = list(timeline(data))
    save(out / "spin.csv", history)
    plot(out / "spin.png", history, scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=c.OUT)
    run(p.parse_args().data)
