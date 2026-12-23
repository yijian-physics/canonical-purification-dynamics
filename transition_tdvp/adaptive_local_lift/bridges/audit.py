"""Check observer bounds, support, physical prefixes, cross-input identity and timings."""

import csv
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

from ...adaptive_spatial_siip.crossing import save, exposure
from ...adaptive_spatial_siip.crossing_reference import GUARD
from ...dynamical_markov.lift import grid as time_grid, reconstruct, strang
from ...dynamical_markov.bridge import S
from ...dynamical_markov.model import TIMES, TC
from .geometry import DATA, KEY, grid
from .halo import DIAGNOSTIC
from .prepare import ARMS, DT, BUDGET, policy

ROOT = Path(__file__).resolve().parents[3]


def value(s):
    if s in ("True", "False"):
        return s == "True"
    if len(s) == 64:
        return s
    try:
        return float(s)
    except ValueError:
        return s


def read(file):
    with gzip.open(file, "rt") if file.suffix == ".gz" else file.open() as f:
        return [{k: value(x) for k, x in r.items()} for r in csv.DictReader(f)]


def hash_check(path, arm, n, override=None):
    m = json.loads((path / "meta.json").read_text())
    p = override if override is not None else policy(arm, n)
    if not isinstance(p, dict):
        p = asdict(p)
    assert m["arm"] == arm and m["n"] == n and p == m["policy"]
    assert hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest() == m["policy_hash"]
    for rel, h in m["files"].items():
        source = (ROOT / rel).resolve()
        assert source.is_relative_to(ROOT) and source.suffix == ".py"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == h, rel
    path = {
        "legacy": "dynamical_markov/lift.py",
        "ranked": "compact_siip/ranked.py",
        "adaptive": "adaptive_local_lift/solver.py",
    }[arm]
    assert "transition_tdvp/" + path in m["files"]


def geometry(data):
    common = {}
    rows = read(data / "geometry.csv")
    key = {(r["n"], r["t"], r["w"], r["r"]): r for r in rows}
    assert len(key) == len(rows) == 148
    for n in (5, 7):
        for t in TIMES:
            common[n, t] = key[n, t, 4, 4]["loss"]
            for k, hs in grid(n, t):
                for h in hs:
                    r = key[n, t, 2 * k, 2 * (k + h)]
                    assert abs(r["ci"] - r["co"] - r["loss"]) < 1e-10
                    assert r["loss"] >= -1e-11 and r["common"] == common[n, t]
                    assert (
                        abs(r["bound"] - np.sqrt(max(0.0, -2 * np.expm1(-r["loss"] / 2)))) < 1e-12
                    )
                    assert r["optimum"] <= min(r["bound"], r["error"]) + 2e-7
                    assert r["rss"] < 2048 and r["unitary"] < 1e-9 and r["fit_s"] > 0
                    assert 0 <= r["outside"] <= 1.0000001 and r["rank"] > 0
                    if t == TC and k < n:
                        assert abs(r["optimum"] - 0.33740104383) < 1e-7
    for w, r, opt, err in [
        (4, 6, 0.01393279, 0.01394045),
        (6, 6, 0.00006063, 0.02281858),
        (6, 8, 0.00006063, 0.00064085),
    ]:
        row = key[5, 0.001, w, r]
        assert abs(row["optimum"] - opt) < 1e-7 and abs(row["error"] - err) < 1e-7
    return common


def preparations(data):
    prep = {}
    for n in (5, 7):
        for arm in ARMS:
            for i in range(2):
                folder = data / "prep" / f"{arm}-{n}-{i}"
                hash_check(folder, arm, n)
                rows = read(folder / "steps.csv.gz")
                summary = read(folder / "summary.csv")
                assert [r["t"] for r in summary] == TIMES
                assert all(
                    r["pair_error"] >= 0 and r["error"] >= 0 and r["drift"] < 1e-8 for r in rows
                )
                a = [r for r in rows if r["phase"] == "A"]
                assert [r["t"] for r in a if r["t"] in TIMES or r["t"] == 0] == [0.0, *TIMES]
                if arm != "ranked":
                    assert [r["t"] for r in a] == [0.0, *(t for t, _, _ in time_grid(TIMES, DT))]
                    assert [(r["t"], r["op"]) for r in rows if r["phase"] == "split"] == [
                        (t, op.kind) for t, h, _ in time_grid(TIMES, DT) for op in strang(n, 0.5, h)
                    ]
                for s in summary:
                    t = s["t"]
                    assert s["arm"] == arm and s["n"] == n and s["copy"] == i
                    assert s["rss"] < 2048 and 0 < s["a_s"] + s["b_s"] <= BUDGET
                    b = [r for r in rows if r["phase"] == "B" and r["t"] == t]
                    if arm == "ranked":
                        u, det = exposure(t, 9.0)
                        assert [r["k"] for r in b if r["final"]] == list(range(n // 2))
                        for j in range(n // 2):
                            req = [r for r in b if r["k"] == j]
                            assert req[0]["u"] == 0 and abs(req[-1]["u"] - u) < 1e-11
                            assert sum(r["det"] for r in req) == int(det)
                            assert all(x["u"] < y["u"] or y["det"] for x, y in zip(req, req[1:]))
                    else:
                        assert s["w"] <= s["r"] < n and s["defect"] < 1e-8
                        assert [r["op"] for r in b] == [op.kind for op in reconstruct(n, t)] + [
                            "endpoint"
                        ]
                    used = [r for r in rows if r["phase"] != "B" and r["t"] <= t] + b
                    assert len(used) == s["count"] and len(s["digest"]) == 64
                    assert max(r["error"] for r in used) == s["half"]
                    assert max(r["pair_error"] for r in used) == s["pair"]
                    assert abs(s["final_pair"] - b[-1]["pair_error"]) < 1e-7
                    assert abs(s["final_half"] - b[-1]["error"]) < 1e-7
                    if i:
                        assert s["digest"] == prep[n, arm, t, 0]["digest"]
                    prep[n, arm, t, i] = s
    return prep


def jobs(n):
    for producer in ("exact", *ARMS):
        for arm in ARMS:
            times = TIMES if producer in ("exact", arm) else KEY
            yield "main", f"joins/{producer}-{arm}-{n}", producer, arm, times, None
    for producer in ("exact", "legacy", "ranked"):
        yield "wide", f"wide/{n}", producer, "legacy", KEY, dict(w=6, r=8, cap=32)
    for r in (6, 8):
        yield f"halo{r}", f"halo/{n}-{r}", "adaptive", "legacy", DIAGNOSTIC, dict(w=6, r=r, cap=32)


def audit(data=DATA):
    assert __debug__
    common = geometry(data)
    prep = preparations(data)
    inputs = {}
    merged = []
    for n in (5, 7):
        for variant, path, producer, arm, times, override in jobs(n):
            folder = data / path
            hash_check(folder, arm, 2 * n, override)
            rows = [r for r in read(folder / "summary.csv") if r["producer"] == producer]
            assert sorted(r["t"] for r in rows) == sorted(times)
            trace = read(folder / "steps.csv.gz")
            for r in rows:
                t = r["t"]
                assert r["arm"] == arm and r["n"] == n and r["common"] == common[n, t]
                assert r["rss"] < 2048 and r["join_s"] > 0 and r["obs_s"] > 0
                assert len(r["input_hash"]) == 64
                inp = inputs.setdefault((n, t, producer), r["input_hash"])
                assert inp == r["input_hash"]
                if producer == "exact":
                    assert r["input_error"] < 1e-10 and r["mode"] == "isolated"
                    price = guard = 0.0
                else:
                    halves = [prep[n, producer, t, i] for i in range(2)]
                    price = sum(s["a_s"] + s["b_s"] for s in halves)
                    guard = max(max(s["pair"] + 2 * GUARD, s["half"] + GUARD) for s in halves)
                    assert abs(r["input_error"] - halves[0]["final_pair"]) < 1e-7
                    assert r["mode"] == ("own" if arm == producer else "shared")
                assert r["prep_upper"] == guard and r["prep_s"] == price
                assert r["total_s"] == price + r["join_s"]
                path = [x for x in trace if x["t"] == t and x.get("producer", producer) == producer]
                assert path[0]["u"] == 0 and path[0]["err"] == r["input_error"]
                assert all(x["u"] < y["u"] <= S for x, y in zip(path, path[1:]))
                assert all(
                    x["err"] >= 0 and len(x["digest"]) == 64 and x["drift"] < 1e-7 for x in path
                )
                if arm != "ranked":
                    assert 2 <= r["w"] <= r["r"] < 2 * n and r["unitary"] < 1e-8
                    assert r["left"] <= n - 1 and n < r["left"] + r["w"]
                    if override:
                        assert r["w"] == override["w"] and r["r"] == override["r"]
                    assert abs(r["ci"] - r["co"] - r["loss"]) < 1e-10
                    assert (
                        r["optimum"]
                        <= min(r["implemented"], np.sqrt(max(0.0, -2 * np.expm1(-r["loss"] / 2))))
                        + 2e-7
                    )
                    if producer == "exact":
                        assert abs(r["implemented"] - r["last"]) <= np.sqrt(2 * r["cut"]) + 2e-7
                peak = max(path, key=lambda x: x["err"])
                assert (
                    r["peak"] == peak["err"]
                    and r["worst"] == peak["u"]
                    and r["last"] == path[-1]["err"]
                )
                upper = max(guard, peak["err"] + 2 * GUARD)
                complete = (
                    r["status"] == "complete" and path[-1]["u"] == S and r["join_s"] <= BUDGET
                )
                assert r["upper"] == upper and r["complete"] == complete
                assert r["passed"] == (complete and upper < 0.01)
                merged.append(dict(variant=variant, **r))
    assert len(merged) == 196
    save(data / "comparisons.csv", merged)
    print("Bridge checks", len(merged), "joins", len(prep), "half checkpoints")
    return merged


if __name__ == "__main__":
    audit()
