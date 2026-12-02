"""Verify off-critical pump journals and optionally regenerate selected roots for replay."""

import argparse
import gzip
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from factor_tdvp.tangent_solver import tn

from . import pump, pump_study

OUT = Path(__file__).parent / "results"


def save(tag):
    c, T, target, witness = pump_study.CASES[tag]
    grid = sorted({q for q in pump_study.MARKS if q <= T} | {T})
    keep = set(grid) & {0.0, c.opening, 0.125, 1.0, 8.0, T}
    data = {}
    times = []
    for t, x, r in pump.evolve(c, grid, target=target, witness_bond=witness):
        if r["accepted"] and t in keep:
            j = len(times)
            times.append(t)
            for i, core in enumerate(x.tensors):
                data[f"x{j}_{i}"] = core
    if set(times) != keep:
        raise ValueError("replay did not attain the expected marked times")
    np.savez_compressed(OUT / f"pump_replay_{tag}.npz", times=times, **data)


def verify():
    cases = completed = gated = closed = stages = count_rank = checked = 0
    maxdiff = 0.0
    for path in sorted(OUT.glob("pump_*.json.gz")):
        with gzip.open(path, "rt") as f:
            q = json.load(f)
        s = q["summary"]
        c = pump.Config(**q["config"])
        nominal, T, goal, work = pump_study.CASES[s["case"]]
        assert asdict(nominal) == q["config"] and (T, goal, work) == (
            s["T"],
            s["target"],
            s["reference_work"],
        )
        current = 0.0
        acc = reject = 0
        for i, r in enumerate(q["path"]):
            if i == 0:
                assert r["accepted"] and r["t"] == 0.0
                continue
            if r["accepted"]:
                assert r["t"] == r["proposed"] > current
                acc += 1
                current = r["t"]
                if s["target"] is not None:
                    assert (
                        r["upper"] <= s["target"]
                        and r["lower"] <= r["upper"]
                        and r["lower"] >= 0.0
                    )
                    if "score" in r:
                        e = r["score"]
                        assert (
                            r["lower"] <= e["upper"] + 3e-9
                            and e["lower"] <= r["upper"] + 3e-9
                        )
            else:
                reject += 1
                assert r["t"] == current and r["upper"] > s["target"]
            assert 1 <= r["bond"] <= c.cap
            for v in r["stages"]:
                assert (
                    v["dimension"] <= 16 * c.n * c.cap**2
                    and 0 <= v["iterations"] <= c.iterations
                )
            stages += len(r["stages"])
            if "floor" in r.get("score", {}):
                e = r["score"]
                assert e["floor"] <= min(e["achievable"], e["upper"]) + 2e-9
                count_rank += 1
        assert (
            acc == s["accepted_steps"]
            and reject == s["rejected"]
            and current == s["reached"]
        )
        assert s["complete"] == (current == s["T"])
        if s["target"] is not None:
            bounds = [
                r["upper"] for r in q["path"] if r["accepted"] and r["kind"] != "vacuum"
            ]
            assert s["accepted_bound"] == max(bounds, default=0.0)
        assert s["last_scored"] == s["reached"]
        cases += 1
        completed += s["complete"]
        gated += s["target"] is not None
        closed += s["target"] is not None and s["complete"]
        archive = OUT / f"pump_replay_{s['case']}.npz"
        if archive.exists():
            with np.load(archive) as states:
                for j, t in enumerate(states["times"]):
                    x = tn.MPS(c.n, max_bond=c.cap)
                    x.tensors = [states[f"x{j}_{i}"] for i in range(c.n)]
                    orig = next(
                        r["score"] for r in q["path"] if r["accepted"] and r["t"] == t
                    )
                    score = pump_study.score(x, t, c.gamma, s["reference_work"], False)
                    diff = max(abs(score[k] - orig[k]) for k in ("lower", "upper"))
                    if diff > 3e-9:
                        raise AssertionError((path, j, diff))
                    maxdiff = max(maxdiff, diff)
                    checked += 1
    report = dict(
        cases=cases,
        complete=completed,
        gated=gated,
        gated_complete=closed,
        force_stages=stages,
        rank_scored_noninitial_endpoints=count_rank,
        replayed_roots=checked,
        max_signed_replay_difference=maxdiff,
    )
    (OUT / "pump_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", nargs="*", default=[])
    args = parser.parse_args()
    for tag in args.save:
        save(tag)
    verify()
