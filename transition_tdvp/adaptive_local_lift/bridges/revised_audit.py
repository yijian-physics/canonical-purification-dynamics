"""Validate the V2-only bridge trials, including comparisons on identical saved inputs."""

from dataclasses import asdict
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ...adaptive_spatial_siip.crossing import save
from ...adaptive_spatial_siip.crossing_reference import GUARD
from ...dynamical_markov.bridge import S
from ...dynamical_markov.model import TIMES
from . import audit as prior_audit
from .geometry import DATA, KEY
from .prepare import BUDGET
from .revised import ARM, JOBS, OUT, policy


def check_meta(folder, arm, n):
    if arm != ARM:
        return prior_audit.hash_check(folder, arm, n)
    m = json.loads((folder / "meta.json").read_text())
    assert (arm, n) == (m["arm"], m["n"])
    current = asdict(policy(arm, n))
    assert m["policy"] == current == json.loads((OUT.parent.parent / "policy2.json").read_text())
    assert (
        m["policy_hash"] == hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()
    )
    assert "transition_tdvp/adaptive_local_lift/refined.py" in m["files"]
    assert "transition_tdvp/adaptive_local_lift/bridges/revised.py" in m["files"]
    for rel, h in m["files"].items():
        p = (prior_audit.ROOT / rel).resolve()
        assert p.is_relative_to(prior_audit.ROOT) and p.suffix == ".py"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h, rel


def revised_audit(out=OUT, prior=DATA):
    assert __debug__ and out.resolve() != prior.resolve()
    common = prior_audit.geometry(prior)
    prepared = prior_audit.preparations(prior)
    with (
        patch.object(prior_audit, "ARMS", (ARM,)),
        patch.object(prior_audit, "hash_check", check_meta),
    ):
        prepared.update(prior_audit.preparations(out))
    for n in (5, 7):
        for t in (0.001, 0.01):
            for copy in range(2):
                assert (
                    prepared[n, ARM, t, copy]["digest"]
                    == prepared[n, "adaptive", t, copy]["digest"]
                )
    inputs = {}
    for r in prior_audit.read(prior / "comparisons.csv"):
        if r["variant"] == "main" and r["arm"] in ("legacy", "ranked"):
            key = (r["n"], r["t"], r["producer"])
            assert inputs.setdefault(key, r["input_hash"]) == r["input_hash"]
    rows = []
    for n in (5, 7):
        for producer, arm in JOBS:
            folder = out / "joins" / f"{producer}-{arm}-{n}"
            check_meta(folder, arm, 2 * n)
            summary = prior_audit.read(folder / "summary.csv")
            steps = prior_audit.read(folder / "steps.csv.gz")
            times = TIMES if producer in ("exact", arm) else KEY
            assert sorted(r["t"] for r in summary) == sorted(times)
            if arm == ARM:
                events = json.loads((folder / "queries.json").read_text())
                assert len(events) == len(summary)
                spec = policy(arm, 2 * n)
                for e, r in zip(events, summary):
                    assert e["j"] == n - 1 and e["d"] == 2 and e["kind"] == "mix"
                    assert e["wide"] == (
                        e["impurity"] > spec.impurity and min(2 * n - 1, spec.r) >= spec.w + 2
                    )
                    q = e["queries"]
                    assert q and all(v["defect"] < 1e-8 and v["reason"] for v in q)
                    assert all(
                        0
                        <= v["off"]
                        <= v["left"]
                        <= n - 1
                        < n
                        < v["left"] + v["w"]
                        <= v["off"] + v["r"]
                        <= 2 * n
                        for v in q
                    )
                    lo = min(v["off"] for v in q)
                    hi = max(v["off"] + v["r"] for v in q)
                    assert e["off"] == lo and e["r"] == hi - lo == r["r"] <= spec.r
                    assert r["w"] == e["width"] <= spec.w and r["left"] == e["left"]
                    assert r["rank"] == e["gate_rank"] and r["cut"] == e["cut"]
                    assert any(
                        v["w"] == e["width"]
                        and v["r"] == e["chosen_r"]
                        and v["rank"] == e["gate_rank"]
                        for v in q
                    )
                    if e["wide"]:
                        assert (
                            len(q) == 1 and q[0]["reason"] == "mixed support" and r["w"] == spec.w
                        )
            for r in summary:
                t = r["t"]
                assert r["n"] == n and r["producer"] == producer and r["arm"] == arm
                assert r["common"] == common[n, t] and r["rss"] < 2048
                assert r["join_s"] > 0 and r["obs_s"] > 0
                key = (n, t, producer)
                if producer != ARM:
                    assert key in inputs
                assert (
                    len(r["input_hash"]) == 64
                    and inputs.setdefault(key, r["input_hash"]) == r["input_hash"]
                )
                if producer == "exact":
                    assert r["mode"] == "isolated" and r["input_error"] < 1e-10
                    price = guard = 0.0
                else:
                    pair = [prepared[n, producer, t, i] for i in range(2)]
                    price = sum(e["a_s"] + e["b_s"] for e in pair)
                    guard = max(max(e["half"] + GUARD, e["pair"] + 2 * GUARD) for e in pair)
                    assert abs(pair[0]["final_pair"] - r["input_error"]) < 1e-7
                    assert r["mode"] == ("own" if producer == arm else "shared")
                assert r["prep_s"] == price and r["prep_upper"] == guard
                assert r["total_s"] == price + r["join_s"]
                path = [s for s in steps if s["t"] == t]
                assert path[0]["u"] == 0 and path[0]["err"] == r["input_error"]
                assert all(a["u"] < b["u"] <= S for a, b in zip(path, path[1:]))
                assert all(
                    v["err"] >= 0 and len(v["digest"]) == 64 and v["drift"] < 1e-7 for v in path
                )
                if arm != "ranked":
                    assert 2 <= r["w"] <= r["r"] < 2 * n and r["unitary"] < 1e-8
                    assert r["left"] <= n - 1 and n < r["left"] + r["w"]
                    assert abs(r["ci"] - r["co"] - r["loss"]) < 1e-10
                    assert (
                        r["optimum"]
                        <= min(r["implemented"], np.sqrt(max(0.0, -2 * np.expm1(-r["loss"] / 2))))
                        + 2e-7
                    )
                    if producer == "exact":
                        assert abs(r["implemented"] - r["last"]) <= np.sqrt(2 * r["cut"]) + 2e-7
                worst = max(path, key=lambda s: s["err"])
                assert worst["err"] == r["peak"] and worst["u"] == r["worst"]
                assert path[-1]["err"] == r["last"]
                upper = max(guard, worst["err"] + 2 * GUARD)
                complete = (
                    r["status"] == "complete" and path[-1]["u"] == S and r["join_s"] <= BUDGET
                )
                assert r["upper"] == upper and r["complete"] == complete
                assert r["passed"] == (complete and upper < 0.01)
                rows.append(r)
    assert len(rows) == 64
    save(out / "comparisons.csv", rows)
    print("V2 bridge checks", len(rows), "joins")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prior", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    revised_audit(args.out, args.prior)
