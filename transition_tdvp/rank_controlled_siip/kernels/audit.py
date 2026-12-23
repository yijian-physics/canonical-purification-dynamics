"""Recompute frozen-probe diagnostics and physical trajectory decisions."""

import argparse
from pathlib import Path

import json
import math
from hashlib import sha256
from statistics import median

from ...adaptive_spatial_siip.crossing import save
from ...adaptive_spatial_siip.crossing_audit import read, audit_case
from . import frames, precondition

MIB = 2**20


def check_sources(recorded, current):
    """Only change since measurement was a timer callback in an unused wrapper."""
    if recorded == current:
        return
    key = "compact_siip/sweep_tiles.py"
    src = (frames.HERE.parents[1] / key).read_bytes()
    before = src.replace(b"*, apply=None, count=None):", b"*, apply=None):").replace(
        b"    apply_pivot = pc if count is None else lambda v: count(pc, v)\n"
        b"    y, log = minres(apply_pivot,",
        b"    y, log = minres(pc,",
    )
    assert src != before
    assert recorded == {**current, key: sha256(before).hexdigest()}


def check_solve(r):
    assert r["iterations"] >= 0 and r["matvecs"] > r["iterations"]
    assert abs(r["residual"] - r["relative_residual"] * r["source_norm"]) < 2e-12
    assert r["source_norm"] == r["initial_residual"]
    assert str(r["converged"]) == str(r["relative_residual"] <= r["rtol"])
    assert r["solver"] in ("minres", "pinched_minres")


def frame_scores(root):
    score = []
    for name, (index, stop, width, limit) in frames.CASES.items():
        data = json.loads((root / "frames" / (name + ".json")).read_text())
        check_sources(data["hashes"], frames.hashes())
        rows = data["rows"]
        assert [x["method"] for x in rows] == frames.actions(name)
        first = rows[0]
        assert len(first["hash"]) == 64 and first["product_relative"] == 0.0
        n = -index if index < 0 else frames.grid()[index].n
        for x in rows:
            assert (x["name"], x["n"], x["width"], x["force"], x["limit"]) == (
                name,
                n,
                width,
                stop,
                limit,
            )
            assert x["rtol"] == (2e-4 if width == 1 else 2e-5)
            assert all(
                x[key] == first[key]
                for key in (
                    "hash",
                    "ranks",
                    "dimension",
                    "source_norm",
                    "baseline_cache",
                    "baseline_peak",
                )
            ) or (
                x["method"] == "pivot"
                and all(x[key] == first[key] for key in ("hash", "ranks", "dimension"))
                and math.isclose(x["source_norm"], first["source_norm"], rel_tol=2e-14)
            )
            assert len(x["ranks"]) == n + 1 and max(x["ranks"]) <= 80
            assert (
                0 <= x["product_relative"] < 1e-11
                and 0 <= x["answer_relative"]
                and math.isfinite(x["answer_relative"])
            )
            assert x["iterations"] <= limit and x["matvecs"] == len(x["times"])
            check_solve(x)
            assert x["setup_s"] > 0 and min(x["times"]) > 0
            assert sum(x["times"]) + x["original_check_s"] <= x["solve_s"]
            assert x["traced_bytes"] >= x["setup_peak_bytes"] >= x["retained_bytes"] > 0
            assert 0 < x["rss_mib"] <= 2048
            if x["method"] == "sweep":
                assert 0 < x["scratch"] <= 16 * 6000000 and 0 < x["cache"] <= 640 * MIB
            score.append(
                dict(
                    name=name,
                    method=x["method"],
                    n=n,
                    width=width,
                    bond=max(x["ranks"]),
                    dimension=x["dimension"],
                    limit=limit,
                    iterations=x["iterations"],
                    calls=x["matvecs"],
                    original_checks=int(x["original_check_s"] > 0),
                    setup_s=x["setup_s"],
                    median_s=median(x["times"]),
                    action_s=sum(x["times"]) + x["original_check_s"],
                    solve_s=x["solve_s"],
                    total_s=x["setup_s"] + x["solve_s"],
                    traced_mib=x["traced_bytes"] / MIB,
                    rss_mib=x["rss_mib"],
                    residual=x["relative_residual"],
                    converged=x["converged"],
                    product_relative=x["product_relative"],
                    solution_relative=x["answer_relative"],
                )
            )
    return score


def trajectory_scores(root):
    out = root / "pinching"
    for n in (7, 9):
        pair = read(out, f"probe{n}.csv")
        assert [x["method"] for x in pair] == list(precondition.ARMS)
        assert len(pair[0]["hash"]) == 64 and pair[0]["hash"] == pair[1]["hash"]
        frame = json.loads(
            (root / "frames" / ("small.json" if n == 7 else "tile.json")).read_text()
        )["rows"][0]
        for x in pair:
            assert x["n"] == n and x["dimension"] == frame["dimension"]
            assert x["source_norm"] == frame["source_norm"] and x["rtol"] == 2e-5
            assert abs(x["relative_residual"] - x["unshifted"]) < 1e-12
            check_solve(x)
    rows = []
    for mode in precondition.ARMS:
        path = out / mode
        meta = json.loads((path / "driver.json").read_text())
        assert meta["method"] == mode
        check_sources(meta["sources"], precondition.hashes())
        assert json.loads((path / "policy.json").read_text()) == vars(frames.scaling.Policy())
        s, _ = audit_case(path, 7, 0.5, "pinch", strict=False)
        assert s["seconds_budget"] == 360 and s["half_mix"] == 9.0 and s["until"] == 1.2
        assert 0 < s["rss_mib"] < 2048
        eqs = read(path, "equations.csv.gz")
        calls = read(path, "calls.csv.gz")
        assert len(eqs) == s["corrected"]
        assert sum(r["iterations"] for r in eqs) == s["iterations"]
        for r in eqs:
            check_solve(r)
            expected = max(2.0e-5, min(0.002, 5e-7 / max(r["source_norm"], 1.0e-15)))
            assert r["rtol"] in (2.0e-5, expected)
            assert r["iterations"] <= 48
            if mode == "metric":
                assert r["pc_bytes"] > 0 and r["pc_s"] + r["pc_setup_s"] <= r["seconds"]
                assert r["inverses"] == r["iterations"] + 1 and r["solver"] == "pinched_minres"
            else:
                assert r["solver"] == "minres"
        mv = sum(r["matvecs"] for r in eqs)
        elapsed = sum(x["action_s"] for x in calls if x.get("action_s"))
        assert mv == sum(x["matvecs"] for x in calls if x.get("matvecs"))
        assert 0 < elapsed <= s["solve_s"]
        keys = [
            "passed",
            "status",
            "peak",
            "peak_phase",
            "peak_t",
            "upper",
            "a_s",
            "b_s",
            "total_s",
            "observer_s",
            "setup_s",
            "source_s",
            "solve_s",
            "retract_s",
            "a_peak",
            "b_peak",
            "layers",
            "rss_mib",
            "max_rank",
            "work_rank",
            "rank_retries",
            "retries",
            "iterations",
        ]
        rows.append(
            dict(
                method=mode,
                **{k: s[k] for k in keys},
                equations=len(eqs),
                matvecs=mv,
                action_s=elapsed,
                per_call=elapsed / mv,
                misses=sum(r["converged"] == "False" for r in eqs),
                pc_bytes=max(r.get("pc_bytes", 0) for r in eqs),
                inverse_s=sum(r.get("pc_s", 0) for r in eqs),
                pc_setup_s=sum(r.get("pc_setup_s", 0) for r in eqs),
            )
        )
    return rows


def audit(root=frames.HERE):
    assert __debug__
    probes = frame_scores(root)
    pairs = trajectory_scores(root)
    save(root / "measurements.csv", probes)
    save(root / "pinching.csv", pairs)
    print(
        len(probes),
        "frozen actions, max relative product error",
        max(x["product_relative"] for x in probes),
    )
    for x in pairs:
        print(
            x["method"], "signed upper", x["upper"], "passed", x["passed"], "seconds", x["total_s"]
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=frames.HERE)
    audit(p.parse_args().root)
