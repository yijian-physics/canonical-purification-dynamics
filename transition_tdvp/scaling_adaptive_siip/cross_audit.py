"""Check new endpoint traces independently of the integrator, including provenance."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from ..adaptive_spatial_siip import crossing_audit as prior
from ..adaptive_spatial_siip.crossing_audit import TIMES, GUARD, read
from ..compact_siip import adaptive
from . import cross
from .cross import ROOT, folder, digest

REPO = ROOT.parents[1]


def load(path):
    return json.loads(path.read_text())


def provenance(path, arm, case, options, solver):
    model = vars(solver.Policy())
    if options.get("mode") == "refined":
        model = {**model, "opening": 0.0005, "join": 0.0005}
    # The first baseline process used the original driver verbatim.
    if case == "primary_9_0.5" and arm == "baseline" and options["seconds"] == 1200:
        assert not (path / "run.json").exists()
        assert load(path / "policy.json") == model
        sources = load(path / "sources.json")
        assert set(sources) == {"adaptive.py", "site.py", "orbit.py", "defect.py", "tiles.py"}
        for f, h in sources.items():
            assert digest(REPO / "transition_tdvp" / "compact_siip" / f) == h
        return None
    if arm == "candidate" or options.get("seconds") == 2400:
        assert (path / "collector.sha256").read_text().strip() == digest(ROOT / "cross_forces.py")
    if arm == "baseline" and options.get("seconds") == 2400:
        assert (path / "retry.sha256").read_text().strip() == digest(
            ROOT / "cross_baseline_retry.py"
        )
    data = load(path / "run.json")
    assert data["arm"] == arm and data["case"] == case and data["params"] == options
    assert data["solver"] == solver.__name__ and data["policy"] == model
    assert data["driver"] == digest(Path(cross.__file__))
    assert 0 < data["high_water_mib"] < 2048
    assert {
        "transition_tdvp/compact_siip/adaptive.py",
        "transition_tdvp/adaptive_spatial_siip/crossing_reference.py",
        solver.__name__.replace(".", "/") + ".py",
    } <= set(data["files"])
    for file, h in data["files"].items():
        src = (REPO / file).resolve()
        assert src.is_relative_to(REPO) and src.suffix == ".py" and digest(src) == h, (src, h)
    if "mode" in options:
        assert load(path / "policy.json") == model
        assert all(
            data["files"]["transition_tdvp/compact_siip/" + f] == h
            for f, h in load(path / "sources.json").items()
        )
    return data["entries"]


def audit_static():
    rows = read(ROOT / "cross_static", "ranks.csv")
    cuts = read(ROOT / "cross_static", "cuts.csv.gz")
    assert len(rows) == 7 * len(TIMES) and len(cuts) == 8 * len(rows)
    assert {(r["t"], r["cap"]) for r in rows} == {
        (t, k) for t in TIMES for k in (16, 24, 32, 40, 48, 64, 80)
    }
    for r in rows:
        assert r["n"] == 9 and r["relative_residual"] < 1e-9 and r["derivative_norm"] > 0
        group = [s for s in cuts if s["t"] == r["t"] and s["cap"] == r["cap"]]
        assert [s["cut"] for s in group] == list(range(1, 9))
        for field in ("state", "velocity"):
            assert max(s[field] for s in group) == r[field + "_lower"] <= r[field + "_tt"] + 1e-12
        assert max(s["outside"] for s in group) == r["outside"]
    (last,) = [r for r in rows if r["t"] == 1.2 and r["cap"] == 40]
    assert abs(last["state_tt"] - 0.00582) < 5e-6


def signed(rows):
    for r in rows:
        assert 0 <= r["drift"] <= r["error"] + 2e-7
        assert 0 <= r["skew"] <= 2 * r["error"] + 2e-7
        if r["negative"] != "":
            assert 0 <= r["negative"] <= r["error"] + 2e-7


def rotated(path, seed):
    rows = read(path, "steps.csv.gz")
    (s,) = read(path, "summary.csv")
    assert s["seed"] == seed and s["n"] == 7 and s["seconds_budget"] == 180
    assert len(rows) == s["steps"] + 1 and s["forces"] > 0 and "coupled" in s["backend"]
    assert [r["idx"] for r in rows] == list(range(len(rows)))
    assert [r["t"] for r in rows if r["t"] in [0.0, *TIMES]] == [0.0, *TIMES]
    assert all(x["t"] < y["t"] for x, y in zip(rows, rows[1:]))
    assert all(x["delta"] == GUARD for x in rows)
    signed(rows)
    worst = max(rows, key=lambda x: x["error"])
    assert s["peak_t"] == worst["t"] and s["peak"] == worst["error"] == max(
        x["error"] for x in rows
    )
    assert s["upper"] == s["peak"] + GUARD < 0.01 and s["passed"] == "True"
    assert s["common"] == max(x["error"] for x in rows if x["t"] in [0.0, *TIMES])
    assert s["status"] == "complete" and s["final"] == rows[-1]["error"] and rows[-1]["t"] == 1.2


def controls(root, name, entries):
    check = prior.audit_pairs if name == "pair" else prior.audit_halfmix
    assert entries == (
        {"evolve": 8, "expose": 48} if name == "pair" else {"evolve": 4, "expose": 20}
    )

    def relocated(path, file):
        return read(root / name if path == root else path, file)

    with patch.object(prior, "read", relocated):
        check(root)


def force_check(path, calls, policy):
    details = read(path, "forces.csv.gz") if (path / "forces.csv.gz").exists() else []
    assert len(details) == sum(c["corrected"] for c in calls)
    for i, c in enumerate(calls):
        rows = [r for r in details if r["call"] == i]
        assert [r["force"] for r in rows] == list(range(int(c["corrected"])))
        assert sum(r["iterations"] for r in rows) == c["iterations"]
        assert sum(r["rel"] > policy.rtol for r in rows) == c["misses"]
        assert sum(r["rel"] > r["rtol"] for r in rows) == c["adaptive_misses"]
        assert sum(r["rtol"] > policy.rtol for r in rows) == c["inexact_steps"]
        if c["status"] == "complete":
            assert sum(r["matvecs"] for r in rows) == c["matvecs"]
            assert c["scratch_bytes"] <= 16 * policy.workspace
        for r in rows:
            assert r["k"] == c["k_id"] and r["clock"] == c["time_id"]
            assert 0 < r["active"] <= r["full"] and 0 <= r["iterations"] <= policy.iterations
            assert r["method"] == ("tile" if c["n_site"] <= 9 else "sweep")
            assert r["rel"] >= 0 and r["source_norm"] >= 0
            tol = policy.rtol
            if c["phase_id"] == "B":
                tol = max(tol, min(0.002, policy.inexact / max(r["source_norm"], 1e-15)))
            assert abs(tol - r["rtol"]) < 1e-12

    def total(field):
        return sum(c.get(field, 0) or 0 for c in calls)

    def peak(field):
        return max(c.get(field, 0) or 0 for c in calls)

    return {
        **{
            k: total(k)
            for k in (
                "matvecs",
                "adaptive_misses",
                "inexact_steps",
                "action_s",
                "fallbacks",
                "select_s",
            )
        },
        **{
            k: peak(k)
            for k in (
                "active_dim",
                "scratch_bytes",
                "tile_cache",
                "real_cache",
                "krylov_bytes",
                "history_bytes",
                "potential_rank",
                "sum_bytes",
                "sum_alloc",
                "solver_rss_mib",
            )
        },
    }


def one(root, arm, case, opts, solver, retry=False):
    path = folder(root, case)
    entries = provenance(path, arm, case, opts, solver)
    if case.startswith("rotated"):
        assert entries == {"evolve": 1}
        rotated(path, opts["seed"])
        return
    if case in ("pair", "halfmix"):
        controls(root, case, entries)
        return
    n, v, mode = opts["n"], opts["V"], opts["mode"]
    s, joins = prior.audit_case(path, n, v, mode, strict=mode != "stress" and not retry)
    assert s["seconds_budget"] == opts["seconds"] and s["until"] == opts["until"]
    assert s["half_mix"] == opts["limit"] and 0 < s["rss_mib"] < 2048
    rows = read(path, "steps.csv.gz")
    calls = read(path, "calls.csv.gz")
    if entries:
        assert entries.get("evolve") == 1 and entries.get("expose", 0) == len(calls) - 1 + sum(
            j["method"] == "candidate" for j in joins
        )
    signed(rows)
    a = {r["t"]: r for r in rows if r["phase"] == "A"}
    assert 0 in a and solver.Policy().opening / (2 if mode == "refined" else 1) in a
    if mode == "long":
        assert {2.0, 4.0, 6.0, 8.0} <= set(a) and not s["layers"]
    if mode == "large":
        assert s["bond"] == 4 and "site" in s["backend"]
    if mode == "stress":
        assert all(len(r["digest"]) == 64 for r in rows)
    if retry:
        assert s["status"] in ("complete", "budget")
    if v and s["status"] == "complete":
        assert "coupled" in s["backend"] and s["corrected"] > 0
    for j, r in enumerate(rows):
        if r["phase"] == "B" and r["idx"] == 0:
            last = a[r["t"]] if r["k"] == 0 else rows[j - 1]
            assert last["t"] == r["t"] and abs(last["error"] - r["error"]) < 2e-7
    assert sum(r["iterations"] for r in calls) == s["iterations"]
    assert sum(r["misses"] for r in calls) == s["misses"]
    assert [c["phase_id"] for c in calls] == ["A"] + ["B"] * (len(calls) - 1)
    assert s["a_s"] == calls[0]["measured_s"]
    assert all(c["accepted"] == c["steps"] for c in calls)
    if arm == "candidate":
        s.update(force_check(path, calls, solver.Policy()))
    elif opts["seconds"] == 2400:
        details = read(path, "forces.csv.gz")
        assert len(details) == s["corrected"]
        for i, c in enumerate(calls):
            group = [r for r in details if r["call"] == i]
            assert [r["force"] for r in group] == list(range(int(c["corrected"])))
            assert sum(r["iterations"] for r in group) == c["iterations"]
            assert sum(r["rel"] > solver.Policy().rtol for r in group) == c["misses"]
            if group:
                assert max(r["rel"] for r in group) == c["max_res"]
            assert all(
                r["source_norm"] >= 0 and r["k"] == c["k_id"] and r["clock"] == c["time_id"]
                for r in group
            )
        s.update(matvecs=sum(r["matvecs"] for r in details))

    prefix = None
    for t, r in a.items():
        if r["error"] + r["delta"] >= 0.01:
            break
        prefix = t
    return dict(arm=arm, case=case, original_bound_prefix=prefix, **s)


def audit(arm, root, subset=(), extended=False):
    if arm == "baseline":
        solver = adaptive
    else:
        from ..compact_siip import scaling as solver
    out = []
    for case, opts in cross.cases():
        if subset and case not in subset:
            continue
        retry = extended and case == "primary_9_0.5"
        record = one(root, arm, case, opts, solver, retry=retry)
        if retry:
            # A resource extension must replay the same numerical path.
            primary = read(folder(root, case), "steps.csv.gz")
            replay = read(folder(root / "extended", case), "steps.csv.gz")
            assert len(primary) <= len(replay)
            for a, b in zip(primary, replay):
                assert all(
                    a[k] == b[k] for k in ("t", "k", "idx", "u", "phase", "det", "final", "ranks")
                )
                assert abs(a["error"] - b["error"]) < 2e-10
            record = one(root / "extended", arm, case, {**opts, "seconds": 2400.0}, solver)
        if record:
            out.append(record)
    if not subset:
        assert len(out) == 18
        prior.write(root / "summary.csv", out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("baseline", "candidate"))
    parser.add_argument(
        "--extended", action="store_true", default=(ROOT / "cross_base" / "extended").is_dir()
    )
    opts = parser.parse_args()
    assert __debug__
    audit_static()
    for arm, name in (("baseline", "cross_base"), ("candidate", "cross_candidate")):
        if opts.arm and opts.arm != arm:
            continue
        rows = audit(arm, ROOT / name, extended=opts.extended)
        print(
            arm,
            len(rows),
            "trajectories with two controls, both rotating realizations and all bridge probes",
        )
        for r in rows:
            print(r["case"], r["status"], r["upper"], r["total_s"])


if __name__ == "__main__":
    main()
