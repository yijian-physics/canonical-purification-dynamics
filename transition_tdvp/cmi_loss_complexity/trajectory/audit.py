"""Recompute coverage from all connected prefixes and all shared-state swaps."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path
import argparse
import numpy as np
from . import campaign as sim


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as src:
        return list(csv.DictReader(src))


def near(a, b, tol=1e-10):
    assert abs(float(a) - float(b)) < tol, (a, b)


def verify(r, n):
    assert 0 <= float(r["error"]) <= 2.0001 and 0 <= float(r["norm_drift"]) < 1e-8
    if r.get("defect"):
        assert 0 <= float(r["defect"]) < 1e-8 and 0 <= float(r["cut"]) <= 1
    if not r.get("loss4"):
        return
    assert r["op"] == "mix"
    assert 0 <= float(r["motion"]) < 2 and -1e-9 < float(r["overlap"]) < 1 + 1e-9
    suffixes = ["4"] + (["6"] if n == 7 else [])
    if r.get("queries"):
        suffixes.append("")
        q = json.loads(r["queries"])
        assert int(r["off"]) == min(b[2] for b in q)
        assert int(r["r"]) == max(b[2] + b[3] for b in q) - int(r["off"]) < min(n, 7)
        j, d = int(r["j"]), int(r["d"])
        for a, w, b, k, _ in q:
            assert w <= 4 and 0 <= b <= a <= j < j + d <= a + w <= b + k <= n
        width = int(r["w"])
        assert 1 <= int(r["gate_rank"]) <= 4**width
        assert any((a, w, k) == (int(r["left"]), width, int(r["picked"])) for a, w, b, k, _ in q)
        assert float(r["best"]) <= min(float(r["refit"]), float(r["actual"])) + 1e-7
        assert abs(float(r["before_cut"]) - float(r["error"])) <= float(r["displacement"]) + 1e-9
    for suffix in suffixes:
        l = float(r["loss" + suffix])
        near(l, float(r["in" + suffix if suffix else "inc"]) - float(r["out" + suffix]))
        assert l >= -1e-10
        assert float(r["best" + suffix]) <= np.sqrt(-2 * np.expm1(-max(l, 0) / 2)) + 1e-7


def upper(rows):
    return max(float(r["error"]) for r in rows) + sim.GUARD


def status(x):
    return "pass" if x < 0.01 else ("loss" if x - 2 * sim.GUARD >= 0.01 else "inconclusive")


def timing(rows, meta):
    near(sum(float(r.get("observer_s") or 0) for r in rows), meta["obs"], 1e-8)


def audit(data=sim.OUT):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    common = sim.identity()
    summary = []
    natural = []
    totals = []
    for i, (n, v) in enumerate(sim.CASES):
        physical = {}
        for producer in sim.ARMS:
            path = data / f"{i}-{producer}"
            meta = {}
            for method in ["prep", *sim.ARMS]:
                z = json.loads((path / f"{method}.json").read_text())
                assert all(z[k] == val for k, val in common.items())
                assert [z[k] for k in ("n", "v", "case", "producer", "method")] == [
                    n,
                    v,
                    i,
                    producer,
                    method,
                ]
                assert z["rss"] < 2048
                meta[method] = z
            assert meta["prep"]["status"] == "complete"
            prep = read(path / "preparations.csv")
            steps = read(path / "steps.csv.gz")
            timing(steps, meta["prep"])
            target = [(t, p) for t in sim.clocks(v) for p in sim.baths(t, v)]
            assert [(float(r["t"]), float(r["p"])) for r in prep] == target
            for r in steps:
                verify(r, n)
                if r.get("loss4"):
                    if r["phase"] == "B":
                        key = (float(r["t"]), float(r["p"]), int(r["j"]))
                        if producer == "ranked":
                            physical[key] = r
                        else:
                            for col in ("loss4", "best4", "in4", "out4"):
                                near(physical[key][col], r[col], 2e-7)
                    natural.append(
                        dict(
                            n=n,
                            V=v,
                            arm=producer,
                            **{
                                k: r[k]
                                for k in [
                                    "phase",
                                    "t",
                                    "p",
                                    "idx",
                                    "j",
                                    "arg",
                                    "motion",
                                    "loss4",
                                    "best4",
                                    "error",
                                    "seconds",
                                    "backend",
                                ]
                            },
                        )
                    )
            A = [r for r in steps if r["phase"] == "A"]
            assert float(A[0]["error"]) < 1e-10 and float(A[0]["t"]) == 0
            assert (
                float(A[-1]["t"]) == sim.clocks(v)[-1]
                and float(A[-1]["elapsed"]) <= sim.DEADLINES["A"]
            )
            if producer == "lift":
                expected = [(0.0, "A", -1)]
                for t, h, _ in sim.lift.grid(sim.clocks(v), 0.05):
                    expected.extend(
                        (t, op.kind, k) for k, op in enumerate(sim.lift.strang(n, v, h))
                    )
                    expected.append((t, "A", -1))
                assert expected == [(float(r["t"]), r["op"], int(r["idx"])) for r in A]
            else:
                assert all(float(a["t"]) < float(b["t"]) for a, b in zip(A, A[1:]))
            running = float(A[-1]["elapsed"])
            for e in prep:
                t, p = float(e["t"]), float(e["p"])
                a = [r for r in A if float(r["t"]) <= t]
                near(a[-1]["t"], t)
                near(a[-1]["elapsed"], e["A"])
                b = [
                    r
                    for r in steps
                    if r["phase"] == "B" and (float(r["t"]), float(r["p"])) == (t, p)
                ]
                assert e["status"] == b[-1]["layer_status"] == "complete"
                assert b[-1]["op"] == "endpoint" and float(e["B"]) <= sim.DEADLINES["B"]
                near(b[-1]["error"], e["input_error"])
                near(b[-1]["elapsed"], e["B"])
                done = [r for r in b if r.get("loss4")]
                assert [int(r["j"]) for r in done] == (list(range(0, n - 1, 2)) if p else [])
                for r in done:
                    if producer == "ranked":
                        near(r["arg"], p)
                        near(r["u"], 9.0 if p == 0.5 else -0.5 * np.log1p(-2 * min(p, 1 - p)))
                    else:
                        near(r["arg"], min(p, 1 - p))
                if p > 0.5 and producer == "lift":
                    assert [r["op"] for r in b[:-1]] == ["w", "mix"] * (n // 2)
                running += float(e["B"])
                near(running, e["cumulative_AB"])
            near(running, meta["prep"]["seconds"])
            for arm in sim.ARMS:
                probes = read(path / f"{arm}.csv.gz")
                timing(probes, meta[arm])
                for r in probes:
                    verify(r, n)
                probe_s = 0.0
                for k, e in enumerate(prep):
                    t, p = float(e["t"]), float(e["p"])
                    a = [r for r in A if float(r["t"]) <= t]
                    b = [
                        r
                        for r in steps
                        if r["phase"] == "B" and (float(r["t"]), float(r["p"])) == (t, p)
                    ]
                    seq = [r for r in probes if int(r["k"]) == k]
                    last = seq[-1]
                    assert (
                        last["probe_status"] == "complete"
                        and float(last["elapsed"]) <= sim.DEADLINES["P"]
                    )
                    assert float(last["conversion"]) < 1e-8
                    for s in seq:
                        assert (
                            s["digest"] == e["digest"]
                            and int(s["j"]) == n // 2 - 1
                            and int(s["d"]) == 2
                        )
                        near(s["arg"], sim.Q)
                        assert (float(s["t"]), float(s["p"])) == (t, p)
                        assert s["arm"] == arm and s["producer"] == producer
                    if arm == "ranked":
                        near(last["u"], sim.U)
                        near(seq[0]["error"], e["input_error"])
                        near(seq[0]["incremental"], last["inc_gap"])
                    pc = ("P", k)
                    if pc not in physical:
                        physical[pc] = last
                    for key in ("motion", "loss4", "best4", "overlap", "in4", "out4"):
                        near(physical[pc][key], last[key])
                    parts = [("A", a), ("B", b), ("P", seq)]
                    first = next(
                        (
                            f"{part}@{s['t']}#{s['idx']}"
                            for part, rows in parts
                            for s in rows
                            if status(upper([s])) != "pass"
                        ),
                        "",
                    )
                    peak = max(upper(rows) for _, rows in parts)
                    probe_s += float(last["elapsed"])
                    summary.append(
                        dict(
                            n=n,
                            V=v,
                            t=t,
                            p=p,
                            schedule=(p == -np.expm1(-t)),
                            producer=producer,
                            arm=arm,
                            mode="connected" if arm == producer else "swap",
                            A_peak=upper(a),
                            B_peak=upper(b),
                            P_peak=upper(seq),
                            input_error=e["input_error"],
                            incremental=last["incremental"],
                            final=last["error"],
                            peak=peak,
                            status=status(peak),
                            first=first,
                            A=e["A"],
                            B=e["B"],
                            probe=last["elapsed"],
                            standalone=float(e["A"]) + float(e["B"]) + float(last["elapsed"]),
                            rss=max(meta["prep"]["rss"], meta[arm]["rss"]),
                            digest=e["digest"],
                            **{
                                col: last.get(col, "")
                                for col in (
                                    "backend",
                                    "motion",
                                    "overlap",
                                    "loss4",
                                    "best4",
                                    "loss6",
                                    "best6",
                                    "w",
                                    "r",
                                    "loss",
                                    "best",
                                    "refit",
                                    "actual",
                                    "before_cut",
                                    "bond",
                                    "inc_gap",
                                    "input_skew",
                                    "input_negative",
                                )
                            },
                        )
                    )
                near(probe_s, meta[arm]["seconds"])
                totals.append(
                    dict(
                        n=n,
                        V=v,
                        producer=producer,
                        arm=arm,
                        A=float(A[-1]["elapsed"]),
                        B=running - float(A[-1]["elapsed"]),
                        probes=probe_s,
                        amortized_s=running + probe_s,
                        observer_s=meta["prep"]["obs"] + meta[arm]["obs"],
                        rows=len(prep),
                    )
                )
    assert len(summary) == 736
    print("Trajectories", Counter((r["producer"], r["arm"], r["status"]) for r in summary))
    sim.save(data.parent / "scores.csv", summary)
    sim.save(data.parent / "natural.csv.gz", natural)
    sim.save(data.parent / "totals.csv", totals)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=sim.OUT)
    audit(parser.parse_args().data)
