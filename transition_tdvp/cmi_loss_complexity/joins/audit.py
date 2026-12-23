"""Replay the bridge scores, coverage, locality checks and matched timing contrasts."""

import argparse, csv, json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
import numpy as np

from . import run as sim
from .contrast import matched


def close(x, y, eps=1.0e-11):
    assert abs(x - y) < eps, (x, y)


def validate(r, i, arm, rep, sha):
    n, v, t, p, schedule = list(sim.cases())[i]
    assert r["case"] == str(i) and r["arm"] == arm and int(r["rep"]) == rep
    assert r["source"] == sha and r["policy"] == sim.hashed(sim.policy(arm))
    f = lambda k: float(r[k])
    assert (f("n"), f("V"), f("t"), f("p"), int(r["schedule"])) == (n, v, t, p, schedule)
    assert 0 < f("prep_s") and 0 < f("update_s") and 0 < f("observer_s")
    assert 0 < f("peak_solver_mib") <= f("peak_process_mib") < 2048
    close(f("prep_s") + f("update_s"), f("total_s"))
    assert 0 <= f("input_error") < 1.0e-8 and 0 <= f("radius") < 1.0e-10
    close(f("overlap"), 0.0)
    close(f("motion"), np.sqrt(2 - 2 * sim.bridge.WEIGHTS[0]), 1.0e-9)
    for label in ("input", "delta", "velocity", "target"):
        assert 1 <= f(label + "_r01") <= f(label + "_r6") and f(label + "_entropy") >= 0.0
    for k in ("2", "4", "6"):
        loss = f("loss" + k)
        close(loss, f("ci" + k) - f("co" + k), 1.0e-9)
        assert loss >= -1.0e-10 and f("co" + k) >= -1.0e-9
        assert f("opt" + k) <= np.sqrt(max(0, -2 * np.expm1(-loss / 2))) + 2.0e-7
        if p == 0.5:
            close(loss, sim.bridge.ENT, 1.0e-10)
            close(f("opt" + k), f("motion"), 2.0e-7)
    steps = json.loads(r["steps_signed"])
    assert steps[0]["u"] == 0 and steps[0]["output"] == r["input_hash"]
    close(steps[0]["error"], f("input_error"))
    assert all(a["u"] < b["u"] for a, b in zip(steps, steps[1:]))
    assert all(
        a["i"] == j and a["error"] >= 0 and len(a["output"]) == 64 and a["rank"] >= 1
        for j, a in enumerate(steps)
    )
    guard = 4.0e-6 + (2 * f("radius") + f("radius") ** 2) * sum(sim.bridge.WEIGHTS)
    peak = max(e["error"] for e in steps)
    close(f("margin"), guard)
    close(f("peak"), peak)
    close(f("upper"), peak + guard)
    close(f("lower"), max(peak - guard, 0))
    close(f("last"), steps[-1]["error"])
    close(f("until"), steps[-1]["u"])
    first = next((s["u"] for s in steps if s["error"] + guard >= 0.01), None)
    assert (f("first") if r["first"] else None) == first
    assert r["status"] == "complete" and f("update_s") <= sim.BUDGET and f("until") == sim.bridge.S
    assert r["outcome"] == (
        "pass" if peak + guard < 0.01 else "loss" if peak - guard >= 0.01 else "inconclusive"
    )
    if arm == "ranked":
        assert r["backend"] == "orbit" and f("max_dim") == 2
        assert f("solves") == 4 * (len(steps) - 2) and f("max_res") < 1.0e-10
        close(f("kappa"), 1 / np.sqrt(np.tanh(steps[1]["u"])))
    elif arm == "disabled":
        assert r["backend"] != "orbit" and f("max_dim") > 2 and f("matvecs") > 0
        close(f("per_action_s"), f("action_s") / f("matvecs"))
    else:
        pol = sim.policy(arm)
        assert r["backend"] == "polar" and len(steps) == 2 and f("depth") == 1
        queries = json.loads(r["queries"])
        assert len(queries) == f("fits")
        assert f("max_query_w") == max(q["w"] for q in queries) <= pol.w
        assert f("max_unitary_defect") < 1.0e-8
        for q in queries:
            assert (
                0
                <= q["off"]
                <= q["left"]
                <= n - 1
                < n + 1
                <= q["left"] + q["w"]
                <= q["off"] + q["r"]
                <= 2 * n
            )
            assert 0 <= q["defect"] < 1.0e-8
        lo = min(q["off"] for q in queries)
        hi = max(q["off"] + q["r"] for q in queries)
        assert lo == f("off") and hi - lo == f("r") == f("max_fit") <= pol.r < 2 * n
        assert any(
            q["w"] == f("w")
            and q["left"] == f("left")
            and q["r"] == f("chosen_r")
            and q["off"] == f("chosen_start")
            and q["rank"] == f("gate_rank")
            for q in queries
        )
        if pol.fixed:
            assert f("w") == pol.w and f("r") == pol.r
        for key in ("ci", "co", "loss", "opt"):
            close(f(key + r["w"]), f("chosen_" + key))
        assert f("chosen_opt") <= min(f("before_cut"), f("refit")) + 2.0e-7
        assert abs(f("last") - f("before_cut")) <= f("displacement") + f("input_error") + 2.0e-7


def contrast(data, grid, sha):
    rows = sim.load_rows(data / "contrast.csv.gz")
    repeats = {(int(r["case"]), int(r["rep"])): r for r in rows}
    assert len(rows) == len(repeats) == 60
    with (data / "profiles.csv").open() as f:
        profiles = {int(r["case"]): r for r in csv.DictReader(f)}
    out = []
    for i, j in matched():
        ratios = []
        for rep in range(3):
            left, right = repeats[i, rep], repeats[j, rep]
            for a, r in [(i, left), (j, right)]:
                validate(r, a, "ranked", rep, sha)
                assert (
                    profiles[a]["input_hash"] == r["input_hash"] == grid[a, "ranked"]["input_hash"]
                )
                bonds = list(map(int, profiles[a]["bonds"].split()))
                assert len(bonds) == 2 * int(r["n"]) - 1 and max(bonds) == int(r["bond"])
                assert bonds[int(r["n"]) - 1] == 1
            for key in (
                "n",
                "V",
                "t",
                "motion",
                "kappa",
                "max_dim",
                "input_r01",
                "target_r01",
                "delta_r01",
                "velocity_r01",
            ):
                close(float(left[key]), float(right[key]), 1.0e-9)
            assert left["outcome"] == right["outcome"] == "pass"
            assert float(left["loss4"]) < 1.0e-4 and float(right["loss4"]) >= 0.1
            ratios.append(float(right["update_s"]) / float(left["update_s"]))
        out.append(
            dict(
                n=left["n"],
                V=left["V"],
                low=i,
                high=j,
                profile_equal=int(profiles[i]["bonds"] == profiles[j]["bonds"]),
                ratio0=ratios[0],
                ratio1=ratios[1],
                ratio2=ratios[2],
                middle=median(ratios),
            )
        )
    sim.save(data / "contrasts.csv", out)
    return out


def audit(data=sim.DATA):
    if not __debug__:
        raise RuntimeError("assertions required")
    sha = sim.manifest()
    for line in (sim.HERE / "campaign.sha256").read_text().splitlines():
        h, file = line.split()
        assert sha256((sim.ROOT / file).read_bytes()).hexdigest() == h
    rows = sim.load_rows(data / "grid.csv.gz")
    grid = {(int(r["case"]), r["arm"]): r for r in rows}
    assert len(grid) == len(rows) == 571
    for i, case in enumerate(sim.cases()):
        ref = grid[i, "ranked"]
        for arm in sim.arms(*case):
            r = grid[i, arm]
            validate(r, i, arm, -1, sha)
            assert all(
                ref[k] == r[k] for k in ("input_hash", "loss4", "opt4", "loss6", "opt6", "motion")
            )
    close(float(grid[0, "4-6-32"]["before_cut"]), 0.01394045, 2.0e-7)
    close(float(grid[0, "6-8-32"]["before_cut"]), 0.00064085, 2.0e-7)
    pairs = []
    for i in sim.paired():
        for rep in range(3):
            trial = []
            for arm in sim.KEYS:
                (r,) = sim.load_rows(data / f"repeat-{i}-{rep}-{arm}.csv.gz")
                validate(r, i, arm, rep, sha)
                assert grid[i, arm]["input_hash"] == r["input_hash"]
                close(float(grid[i, arm]["upper"]), float(r["upper"]), 1.0e-8)
                trial.append(r)
            pair = dict(case=i, rep=rep, v2_s=trial[0]["update_s"], ranked_s=trial[1]["update_s"])
            if all(r["outcome"] == "pass" for r in trial):
                pair["ratio"] = float(pair["v2_s"]) / float(pair["ranked_s"])
                pair["total_ratio"] = float(trial[0]["total_s"]) / float(trial[1]["total_s"])
            pairs.append(pair)
    sim.save(data / "pairs.csv", pairs)
    contrasts = contrast(data, grid, sha)
    count = Counter((r["arm"], r["outcome"]) for r in rows)
    print("Isolated bridge inventory", count)
    for values in (
        [r["middle"] for r in contrasts],
        [r["middle"] for r in contrasts if r["profile_equal"]],
    ):
        print("Matched ratios", len(values), median(values), min(values), max(values))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=sim.DATA)
    audit(p.parse_args().out)
