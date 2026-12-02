"""Replay selected numerical roots and reconcile the S120 trajectory and gate journals."""

import argparse
import csv
import gzip
import json
from math import ceil, exp, log10
import numpy as np
from ..vacuum_spatial_tdvp.observers import _state
from .spin import Config, trajectory
from .spin_study import cases, OUT, aggregate
from .spin_guard import aggregate as aggregate_guard
from .spin_score import score


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def replay(names):
    for name in names:
        cfg = cases()[name]
        arrays = {}
        times = []
        for t, x, _ in trajectory(cfg):
            if t in (cfg.opening, 0.03125, 0.125, 1.0, cfg.target):
                for j, a in enumerate(x.tensors):
                    arrays[f"r{len(times)}_{j}"] = a
                times.append(t)
        np.savez_compressed(OUT / (name + ".npz"), times=times, **arrays)


def conditioning(n, t, gamma):
    q = exp(-(4 + 2 * gamma) * t)
    return 0.5 * ceil(n / 2) * log10((1 + q) / (1 - q))


def verify():
    aggregate()
    aggregate_guard()
    runs = checks = replayed = completed = 0
    for f in sorted(OUT.glob("*.json.gz")):
        a = read(f)
        s = a["summary"]
        rows = a["rows"]
        cfg = Config(**a["config"])
        clock = [r["t"] for r in rows]
        assert clock[0] == 0.0 and all(u < v for u, v in zip(clock, clock[1:]))
        assert s["reached"] == clock[-1] and s["complete"] == (clock[-1] == cfg.target)
        assert s["force_calls"] == sum(len(r["stages"]) for r in rows)
        assert s["peak_lower"] == max(r["score"]["lower"] for r in rows)
        assert s["peak_upper"] == max(r["score"]["upper"] for r in rows)
        for r in rows:
            z = r["score"]
            assert 0 <= z["lower"] <= z["upper"] + 1e-8 and r["bond"] <= cfg.cap
            if "rank_floor" in z:
                assert z["rank_floor"] <= min(z["achievable"], z["upper"]) + 1e-10
        saved = OUT / (s["case"] + ".npz")
        if saved.exists():
            with np.load(saved) as d:
                for k, t in enumerate(d["times"]):
                    x = _state([d[f"r{k}_{j}"] for j in range(cfg.n)])
                    q = score(x, float(t), cfg.gamma)
                    prev = rows[clock.index(float(t))]["score"]
                    assert (
                        max(abs(prev[key] - q[key]) for key in ("lower", "upper"))
                        < 1e-7
                    )
                    replayed += 1
        runs += 1
        checks += len(rows)
        completed += int(s["complete"])
    guarded = accepts = rejects = gcomplete = 0
    for f in sorted(OUT.glob("*.guard.gz")):
        a = read(f)
        s = a["summary"]
        t = 0.0
        peak = 0.0
        for r in a["rows"]:
            if r["accepted"]:
                if r["kind"] != "initial":
                    assert r["t"] > t and r["upper"] <= s["target"]
                    accepts += 1
                t = r["t"]
                peak = max(peak, r["upper"])
            else:
                assert r["t"] == t
                rejects += 1
        assert (
            t == s["reached"]
            and (t == s["T"]) == s["complete"]
            and abs(s["max_bound"] - peak) < 1e-14
        )
        assert s["max_sector"] <= s["max_sector_budget"]
        guarded += 1
        gcomplete += int(s["complete"])
    with (OUT / "sylvester_condition.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["n", "gamma", "t", "log10_full_root_condition_lower"])
        for n in (4, 8, 16, 32, 64):
            for g in (0.0, 0.25, 1.0):
                for t in (1 / 256, 1 / 32, 1 / 8, 0.5, 1.0):
                    w.writerow([n, g, t, conditioning(n, t, g)])
    result = dict(
        practical_cases=runs,
        completed=completed,
        every_endpoint_scores=checks,
        replayed_snapshots=replayed,
        guard_cases=guarded,
        guard_completed=gcomplete,
        guard_accepted_noninitial=accepts,
        guard_rejected=rejects,
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", nargs="*")
    a = p.parse_args()
    if a.replay:
        replay(a.replay)
    verify()
