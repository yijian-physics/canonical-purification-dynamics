"""Recompute bath completion, cost and accuracy from measured step and call ledgers."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from ...compact_siip import scaling, adaptive, rank_retry
from . import layer, probes, pilot, cap
from .layer import ref, protocol, digest


def context(root, driver):
    settings = json.loads((root / "context.json").read_text())
    assert digest(driver.__file__) == settings["driver"]
    assert 0 < settings["rss"] < 2048
    if driver is not cap:
        solver = probes.choose(settings.get("arm", "base"))
        files = (layer, protocol, ref, solver, adaptive)
        if driver is pilot:
            files += (rank_retry,)
        assert settings["files"] == {mod.__name__: digest(mod.__file__) for mod in files}
    return settings


def ranks(row):
    return list(map(int, row["ranks"].split()))


def verify_step(row, n, t, k):
    assert int(row["n"]) == n and float(row["t"]) == t and int(row["k"]) == k
    assert len(row["digest"]) == 64 and len(ranks(row)) == n - 1 and min(ranks(row)) >= 1
    assert float(row["guard"]) == ref.GUARD and float(row["radius"]) == ref.radius(n, t)
    assert float(row["error"]) >= 0 and 0 <= float(row["drift"]) <= float(row["error"]) + 2.0e-7
    assert 0 <= float(row["skew"]) <= 2 * float(row["error"]) + 2.0e-7
    assert abs(float(row["upper"]) - float(row["error"]) - ref.radius(n, t) - ref.GUARD) < 1.0e-14
    assert abs(float(row["p"]) + 0.5 * np.expm1(-2 * float(row["u"]))) < 1.0e-14


def verify_a(path, n):
    a = ref.read(path / "a.csv")
    for j, row in enumerate(a):
        t = float(row["t"])
        verify_step(row, n, t, -1)
        assert int(row["idx"]) == j and float(row["u"]) == 0
        assert (j == 0 and t == 0) or (j > 0 and t > float(a[j - 1]["t"]))
    return a


def check_b(path, name, n, t, budget, source, a_ok):
    calls = ref.read(path / "calls.csv")
    states = ref.read(path / "steps.csv.gz")
    forces = ref.read(path / "forces.csv.gz") if (path / "forces.csv.gz").is_file() else []
    assert len(states) == sum(int(c["count"]) for c in calls)
    assert len(forces) == sum(int(c["corrected"]) for c in calls)
    prev = source
    done = 0
    charge = 0.0
    for k, c in enumerate(calls):
        assert (
            int(c["k"]) == k
            and int(c["n"]) == n
            and float(c["t"]) == t
            and int(c["budget"]) == budget
        )
        assert charge < budget and float(c["dt"]) >= float(c["seconds"]) > 0
        assert 0 <= float(c["charged_s"]) - charge - float(c["dt"]) + 1.0e-10 < 0.01
        charge = float(c["charged_s"])
        assert 0 < float(c["rss"]) < 2048
        part = [s for s in states if int(s["k"]) == k]
        assert [int(s["idx"]) for s in part] == list(range(int(c["count"])))
        assert part[0]["digest"] == prev and float(part[0]["u"]) == 0
        assert max(max(ranks(s)) for s in part) == int(c["max_rank"])
        assert int(c["max_rank"]) <= 80
        for s in part:
            verify_step(s, n, t, k)
        assert all(float(x["u"]) < float(y["u"]) for x, y in zip(part, part[1:]))
        details = [r for r in forces if int(r["k"]) == k]
        assert [int(r["idx"]) for r in details] == list(range(int(c["corrected"])))
        assert sum(int(r["iterations"]) for r in details) == int(c["iterations"])
        assert all(0 <= float(r["rel"]) and 0 < int(r["matvecs"]) for r in details)
        assert sum(float(r["rtol"]) > 2e-5 for r in details) <= int(c["inexact_steps"])
        if c.get("strict_retries"):
            split = int(c["retry_trial_forces"])
            assert int(c["strict_retries"]) == 1 and split <= len(details)
            assert any(float(r["rtol"]) > 2.0e-5 for r in details[:split])
            assert all(float(r["rtol"]) == 2.0e-5 for r in details[split:])
            assert float(c["retry_trial_s"]) <= float(c["seconds"])
            if c["status"] == "complete":
                assert split < len(details) and float(c["retry_distance"]) >= 0
                grew = any(2 * b**3 >= 3 * a**3 for a, b in zip(ranks(part[0]), ranks(part[-1])))
                assert grew == bool(int(c["retry_survived"]))
        prev = part[-1]["digest"]
        if c["status"] == "complete":
            assert abs(float(part[-1]["u"]) - protocol.exposure(t, 9.0)[0]) < 1.0e-13
            assert sum(int(r["matvecs"]) for r in details) == int(c["matvecs"])
            assert sum(float(r["rtol"]) > 2.0e-5 for r in details) == int(c["inexact_steps"])
            assert sum(float(r["rel"]) > 2.0e-5 for r in details) == int(c["misses"])
            assert sum(float(r["rel"]) > float(r["rtol"]) for r in details) == int(
                c["adaptive_misses"]
            )
            done += 1
        else:
            assert k == len(calls) - 1
    assert 0 <= done <= len(calls) <= n // 2
    peak = max(states, key=lambda x: float(x["upper"]))
    upper = float(peak["upper"])

    def total(key):
        return sum(int(c.get(key) or 0) for c in calls)

    def cost(key):
        return sum(float(c.get(key) or 0.0) for c in calls)

    mv = total("matvecs")
    out = dict(
        method=name,
        n=n,
        t=t,
        budget=budget,
        completed=done,
        required=n // 2,
        status="complete"
        if done == n // 2
        else "budget"
        if calls[-1]["status"] == "complete"
        else calls[-1]["status"],
        peak_k=int(peak["k"]),
        peak_u=float(peak["u"]),
        raw=float(peak["error"]),
        radius=float(peak["radius"]),
        guard=ref.GUARD,
        upper=upper,
        passed=(done == n // 2 and upper < 0.01 and a_ok),
        rank=max(int(c["max_rank"]) for c in calls),
        work=max(int(c["work_rank"]) for c in calls),
        iterations=total("iterations"),
        matvecs=mv,
        strict_retries=total("strict_retries"),
        strict_survived=total("retry_survived"),
        retry_s=cost("retry_trial_s"),
        rank_retries=total("rank_retries"),
        time_s=charge,
        action_s=cost("action_s"),
        solve_s=cost("solve_s"),
        mean_action_ms=1000 * cost("action_s") / max(1, mv),
        rss=max(float(c["rss"]) for c in calls),
        observer_s=sum(float(r["observer_s"]) for r in states),
    )
    return out, states, calls


def compare(a, b):
    for x, y in zip(a, b):
        assert all(x[k] == y[k] for k in ("digest", "u", "k", "idx", "t"))


def pilots(root):
    records = {}
    starts = set()
    for mode in pilot.MODES:
        for budget in (60, 120):
            path = root / f"pilot_{mode}_{budget}"
            meta = context(path, pilot)
            assert meta["mode"] == mode and meta["budget"] == budget
            policy = scaling.Policy(**({"inexact": 0.0} if mode == "strict" else {}))
            assert meta["policy"] == asdict(policy)
            a = verify_a(path, 65)
            assert [float(r["t"]) for r in a] == [0.0, 0.001]
            source = a[-1]["digest"]
            starts.add(source)
            records[mode, budget] = check_b(
                path, mode, 65, 0.001, budget, source, max(float(r["upper"]) for r in a) < 0.01
            )
        compare(records[mode, 60][1], records[mode, 120][1])
    assert len(starts) == 1
    first = [records[m, 60][1][1] for m in pilot.MODES]
    assert first[1]["digest"] == first[2]["digest"] and first[0]["digest"] != first[1]["digest"]
    assert [i + 1 for i, (a, b) in enumerate(zip(ranks(first[0]), ranks(first[1]))) if a != b] == [
        2,
        3,
    ]
    stage = []
    for mode in pilot.MODES:
        rec, states, calls = records[mode, 120]
        for i, j in ((0, 1), (1, 24), (24, 32)):
            subset = calls[i:j]
            if len(subset) != j - i or any(c["status"] != "complete" for c in subset):
                continue
            stage.append(
                dict(
                    mode=mode,
                    first=i + 1,
                    last=j,
                    time_s=sum(float(c["dt"]) for c in subset),
                    max_rank=max(int(c["max_rank"]) for c in subset),
                    iterations=sum(int(c["iterations"]) for c in subset),
                    actions=sum(int(c["matvecs"]) for c in subset),
                    action_s=sum(float(c["action_s"]) for c in subset),
                )
            )
    protocol.save(root / "pilot_groups.csv", stage)
    return [r[0] for r in records.values()]


def caps(root):
    sources = set()
    results = []
    for strict in (0, 1):
        path = root / f"cap_8_{strict}"
        meta = context(path, cap)
        assert meta["layer"] == digest(layer.__file__) and meta["solver"] == digest(
            scaling.__file__
        )
        assert meta["policy"] == asdict(
            scaling.Policy(cap=8, **({"inexact": 0.0} if strict else {}))
        )
        sources.add(meta["a"])
        results.append(check_b(path, f"cap8_{strict}", 17, 0.01, 60, meta["a"], True)[0])
    assert len(sources) == 1
    return results


def validate(root, spins, arms):
    results = {}
    for arm in arms:
        for n in (17, 33, 65):
            src = probes.stress_dir(spins / arm, n)
            original = [r for r in ref.read(src / "steps.csv.gz") if float(r["t"]) <= 0.01]
            solver = probes.choose(arm)
            budgets = [60] + ([240] if n == 17 else [])
            if (root / f"{arm}_{n}_120").exists():
                budgets.append(120)
            for budget in budgets:
                path = root / f"{arm}_{n}_{budget}"
                settings = context(path, probes)
                assert (
                    settings["n"] == n and settings["arm"] == arm and settings["budget"] == budget
                )
                assert settings["solver"] == solver.__name__ and settings["policy"] == asdict(
                    solver.Policy()
                )
                a = verify_a(path, n)
                assert [r["digest"] for r in a] == [r["digest"] for r in original]
                for x, y in zip(a, original):
                    assert x["t"] == y["t"] and abs(float(x["error"]) - float(y["error"])) < 1.0e-9
                for row in a:
                    t = float(row["t"])
                    if t not in layer.CLOCKS or (budget == 240 and t != 0.01):
                        continue
                    ok = all(float(r["upper"]) < 0.01 for r in a if float(r["t"]) <= t)
                    trial = check_b(path / str(t), arm, n, t, budget, row["digest"], ok)
                    results[arm, n, t, budget] = trial
                    if budget != 60:
                        compare(results[arm, n, t, 60][1], trial[1])
    if "base" in arms:
        for budget in (60, 120):
            if ("base", 65, 0.001, budget) in results:
                compare(
                    ref.read(root / f"pilot_default_{budget}" / "steps.csv.gz"),
                    results["base", 65, 0.001, budget][1],
                )
    if len(arms) == 2:
        for n in (17, 33, 65):
            both = all((arm, n, 0.001, 120) in results for arm in arms)
            assert both or all((arm, n, 0.001, 120) not in results for arm in arms)
            if any(results[arm, n, 0.001, 60][0]["status"] == "budget" for arm in arms):
                assert both
    return [r[0] for r in results.values()]


def audit(root=layer.DATA, spins=layer.ROOT.parent, arms=("base", "new")):
    if not __debug__:
        raise RuntimeError("Python assertions required")
    report = pilots(root) + caps(root)
    if arms:
        report += validate(root, spins, arms)
    if len(arms) == 2:
        from . import phase

        phase.audit(root)
        protocol.save(root / "summary.csv", report)
    for r in report:
        print(
            r["method"],
            r["n"],
            r["t"],
            r["budget"],
            r["completed"],
            r["passed"],
            round(r["upper"], 8),
            round(r["time_s"], 2),
            r["rank"],
            r["strict_retries"],
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=layer.DATA)
    p.add_argument("--spins", type=Path, default=layer.ROOT.parent)
    p.add_argument("--partial", choices=("pilot", "base"))
    args = p.parse_args()
    arms = {"pilot": (), "base": ("base",), None: ("base", "new")}
    audit(args.root, args.spins, arms[args.partial])
