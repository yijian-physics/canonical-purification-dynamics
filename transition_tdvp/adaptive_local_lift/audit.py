"""Recompute endpoint grades, schedule, locality, costs and matched ratios."""

import csv, gzip, json, itertools
from dataclasses import asdict
from statistics import median
from unittest.mock import patch
import numpy as np
from ..dynamical_markov.lift_run import save
from . import batch, connected as sim, replay
from .connected import DATA, HERE, load, digest, old
from .ranked_runs import audit as ranked
from .large import radius


def table(p):
    with gzip.open(p, "rt") if p.suffix == ".gz" else p.open() as f:
        return list(csv.DictReader(f))


def manifests():
    for name in ["frozen.sha256", "revision.sha256"]:
        for line in (HERE / name).read_text().splitlines():
            sha, path = line.split()
            assert digest(HERE.parents[1] / path) == sha, path
    for name, pol in [("policy", sim.Policy()), ("policy2", replay.refined.Policy())]:
        assert json.loads((HERE / (name + ".json")).read_text()) == asdict(pol)


def check_call(x, n, policy):
    op = x["op"]
    j, d = op["j"], op["width"]
    m = x["meta"]
    left, w = m["left"], m["width"]
    assert 0 <= left <= j and j + d <= left + w <= n
    assert 0 <= m["defect"] < 1e-8 and 0 <= m["cut"] < 1
    if policy:
        assert m["drift"] < 1e-9
        if op["kind"] == "mix":
            q = m["queries"]
            assert m["off"] == min(k["off"] for k in q)
            assert m["r"] == max(k["off"] + k["r"] for k in q) - m["off"]
            assert w <= policy["w"] and w <= m["r"] <= policy["r"] and m["r"] < n
            for k in q:
                assert k["defect"] < 1e-8 and 1 <= k["rank"] <= 4 ** k["w"]
                assert (
                    0 <= k["off"] <= k["left"] <= j
                    and j + d <= k["left"] + k["w"] <= k["off"] + k["r"] <= n
                )
                assert k["w"] <= policy["w"]
            assert any(k["r"] == m["chosen_r"] and k["w"] == w and k["left"] == left for k in q)
            if "impurity" in policy:
                assert m["wide"] == (
                    m["impurity"] > policy["impurity"]
                    and min(n - 1, policy["r"]) >= policy["w"] + 2
                )


def checked(r):
    assert min(r["error"], r["radius"]) >= 0
    assert abs(r["error"] + r["radius"] + 2e-6 - r["upper"]) < 1.0e-13
    return max(0.0, r["error"] - r["radius"] - 2e-6)


def analyze(path):
    z = load(path)
    p = z["params"]
    n, V, arm = p["n"], p["v"], p["arm"]
    v2 = "revision" in z
    assert z["manifest"] == digest(HERE / "frozen.sha256") and z["driver"] == digest(
        HERE / "connected.py"
    )
    if v2:
        assert z["revision"] == digest(HERE / "revision.sha256") and z["adapter"] == digest(
            HERE / "replay.py"
        )
    if arm == "new":
        assert z["policy"] == asdict(replay.refined.Policy() if v2 else sim.Policy())
    assert z["rss"] < 2048 and z["observer"] > 0
    with patch.object(sim, "SEED", replay.SEED if v2 else 829617):
        rot = sim.geometry(n) if p["rotated"] else None
    clocks = [t for t in sim.model.TIMES if t <= p["end"]]
    if p["dense"]:
        clocks = sorted(set(clocks + [j / 100 for j in range(9, 21)]))
    expected = []
    for i, (t, h, anchor) in enumerate(old.grid(clocks, p["dt"])):
        expected.append((i, t, "A", sim.schedule(n, V, h, rot)))
        if anchor and t in sim.model.TIMES and (n <= 13 or not V or t <= 0.01):
            expected.append((i, t, "B", old.reconstruct(n, t)))
    pos = 0
    points = []
    good = True
    goodA = True
    through = verified = 0.0
    high = highA = low = 2.0e-6
    worst = {}
    raw = B = 0.0
    group = path.parent.name
    ident = path.name.split(".json")[0]
    cat = "local"
    A = 0.0
    for i, r in enumerate(z["rows"]):
        idx, t, phase, ops = expected[i]
        assert (idx, t, phase) == (r["idx"], r["t"], r["phase"])
        events = z["events"][pos : pos + len(ops)]
        pos += len(ops)
        assert len(events) == len(ops)
        for k, (op, e) in enumerate(zip(ops, events)):
            assert e["op"] == asdict(op) and (e["idx"], e["t"], e["phase"], e["k"]) == (
                idx,
                t,
                phase,
                k,
            )
            check_call(e, n, z["policy"])
        tests = events + [r]
        m = max(tests, key=lambda x: x["upper"])
        lower = max(map(checked, tests))
        high = max(high, m["upper"])
        low = max(low, lower)
        raw = max(raw, max(q["error"] for q in tests))
        if not worst or m["upper"] > worst["upper"]:
            worst = dict(m, phase=phase, t=t)
        assert r["peak"] == m["upper"] and r["drift"] < 1e-9
        if phase == "A":
            assert r["A"] >= A and r["B"] == 0
            A = r["A"]
            highA = max(highA, r["peak"])
            goodA = goodA and highA < 0.01
            if goodA:
                verified = t
        else:
            assert r["A"] == A and r["B"] > 0
            B += r["B"]
        good = good and high < 0.01
        if good and phase == "B":
            through = t
        assert abs(r["total"] - A - B) < 1e-7 and r["standalone"] == A + r["B"]
        bill = r["bill"]
        if bill["max_fit"] == n:
            cat = "full gate" if bill["max_width"] == n else "global fit"
        if z["policy"]:
            assert cat == "local" and bill["max_fit"] <= 6
        points.append(
            dict(
                group=group,
                id=ident,
                n=n,
                V=V,
                arm=arm,
                phase=phase,
                t=t,
                error=r["error"],
                radius=r["radius"],
                upper=r["upper"],
                split=r["split"],
                prefix_peak=r["peak"],
                lower=lower,
                through_upper=high,
                A_peak=highA,
                standalone_peak=max(highA, r["peak"]),
                A=A,
                B=r["B"],
                standalone=r["standalone"],
                total=r["total"],
                observer=r["observer"],
                **bill,
            )
        )
    assert z["stop"] or (len(points) == len(expected) and pos == len(z["events"]))
    if z["stop"]:
        assert z["stop"] == "budget"
        for k, e in enumerate(z["events"][pos:]):
            idx, t, phase, ops = expected[len(points)]
            assert e["op"] == asdict(ops[k]) and e["k"] == k and e["phase"] == phase
            check_call(e, n, z["policy"])
            low = max(low, checked(e))
            if e["upper"] > high:
                worst = e
            high = max(high, e["upper"])
            raw = max(raw, e["error"])
    w = max(r["max_width"] for r in points)
    fit = max(r["max_fit"] for r in points)
    timed = z["A"] + z["B"]
    passed = good and not z["stop"] and (n > 9 and V or timed <= z["budget"])
    status = (
        "loss"
        if low >= 0.01
        else ("budget" if z["stop"] else ("pass" if passed else "inconclusive"))
    )
    duties = [x["meta"] for x in z["events"] if x["op"]["kind"] == "mix"]
    return dict(
        group=group,
        id=ident,
        n=n,
        V=V,
        arm=arm,
        category=cat,
        rot=p["rotated"],
        requested=p["end"],
        last=points[-1]["t"],
        verified_A=verified,
        verified_AB=through,
        status=status,
        stop=z["stop"],
        raw=raw,
        upper=high,
        lower_peak=low,
        worst=worst["t"],
        phase=worst["phase"],
        radius=worst["radius"],
        A=z["A"],
        B=z["B"],
        cost=timed,
        budget=z["budget"],
        rss=z["rss"],
        observer=z["observer"],
        w=w,
        r=fit,
        w_frac=w / n,
        r_frac=fit / n,
        depth=max(x["depth"] for x in points),
        rank=max(x["max_bond"] for x in points),
        gate_rank=max(x["gate_rank"] for x in duties),
        gates=len(z["events"]),
        queries=sum(len(x.get("queries", [0])) for x in duties),
        max_defect=max(e["meta"]["defect"] for e in z["events"]),
    ), points


def series(records):
    out = []
    for rep in range(3):
        path = DATA / "series" / f"17_{rep}_ranked"
        meta = ranked.context(path)
        pts, calls, layers = [
            ranked.read(path, key) for key in ("steps.csv.gz", "calls.csv.gz", "layers.csv")
        ]
        with patch.object(ranked.early, "schedule", lambda n: ([0.0, 0.001, 0.01], [0.001, 0.01])):
            ranked.validate_early(path, 17, meta, pts, calls, layers)
        assert all(x["done"] == 8 for x in layers)
        for x in pts:
            assert abs(x["delta"] - radius(17, x["t"]) - 2.0e-6) < 1.0e-11
        peak = max(x["delta"] + x["error"] for x in pts)
        total = sum(x["measured_s"] for x in calls)
        assert peak < 0.01
        records.append(
            dict(
                group="series",
                id=path.name,
                n=17,
                V=0.5,
                arm="ranked",
                category="MPO",
                status="pass",
                upper=peak,
                cost=total,
                rss=meta["high_water_mib"],
                observer=sum(p["observer_s"] for p in pts),
            )
        )
        for group, n in [("pairs", 7), ("pairs", 17), ("series", 17), ("pairs", 5)]:
            ids = {
                x["arm"]: x
                for x in records
                if x["group"] == group and x["id"].startswith(f"{n}_{rep}_")
            }
            assert ids["new"]["status"] == "pass"
            for name, x in ids.items():
                if name == "new":
                    continue
                new = ids["new"]
                ratio = x["cost"] / new["cost"] if x["status"] == "pass" else ""
                out.append(
                    dict(
                        group=group,
                        n=n,
                        rep=rep,
                        baseline=name,
                        old=x["cost"],
                        new=new["cost"],
                        peak=x["upper"],
                        peak_new=new["upper"],
                        ratio=ratio,
                        rss=x["rss"],
                        new_rss=new["rss"],
                        status=x["status"],
                    )
                )
    for arm in ["4-6-32", "4-6-8"]:
        gains = [x["ratio"] for x in out if x["group"] == "series" and x["baseline"] == arm]
        assert len(gains) == 3 and median(gains) >= 1.333
    save(HERE / "pairs.csv", out)


def diagnostics():
    orig = DATA / "original"
    exact = table(orig / "exact.csv.gz")
    assert len(exact) == 222
    assert abs(max(float(x["best"]) for x in exact if x["phase"] == "A") - 0.00421467) < 1e-6
    historical = []
    for name in ["legacy", "full9_0", "full9_0.5"]:
        end = table(orig / (name + ".csv"))
        gates = table(orig / ("gate.csv.gz" if name == "legacy" else name + ".csv.gz"))
        assert [
            float(x["t"]) for x in end if x["phase"] == "B" and float(x["t"])
        ] == sim.model.TIMES
        assert max(float(r["max_unitary_defect"]) for r in end) < 1e-8
        for r in end:
            es = [
                float(x["error"])
                for x in gates
                if x["step"] == r["step"] and x["phase"] == r["phase"]
            ]
            assert float(r["prefix_peak"]) == max(es, default=0)
        peak = max(max(float(x["prefix_peak"]), float(x["error"])) for x in end) + 2e-6
        if name == "legacy":
            assert abs(float(end[-2]["error"]) - 0.18942912) < 1e-5 and peak > 0.60
        else:
            assert peak < 0.01
        final = end[-1]
        budget = {"legacy": 360, "full9_0": 120, "full9_0.5": 1200}[name]
        time = float(final["amortized_s"])
        historical.append(
            dict(
                name=name,
                **{k: final[k] for k in ("n", "V", "w", "r", "cap", "dt")},
                peak=peak,
                cost=time,
                budget=budget,
                rss=max(float(x["rss_mib"]) for x in end),
                observer=final["observer_s"],
                status="loss" if peak >= 0.01 else "over budget" if time > budget else "pass",
            )
        )
    save(HERE / "original.csv", historical)
    for V in (0.0, 0.5):
        x = table(DATA / f"natural_{V}.csv.gz")
        assert len(x) == 222
        for r in x:
            val = lambda k: float(r[k])
            assert abs(val("loss") - val("incoming") + val("outgoing")) < 1e-10
            assert (
                val("loss") >= -1e-9
                and val("best") <= min(val("bound"), val("implemented"), val("refit")) + 1e-6
            )
    trials = table(DATA / "branches.csv")
    for _, q in itertools.groupby(trials, lambda r: (r["phase"], r["t"])):
        q = list(q)
        assert len(set(x["input"] for x in q)) == 1 and len(q) == 4 + int(q[0]["phase"] == "A")


def secondary():
    rows = table(DATA / "kernel.csv")
    assert len(rows) == 7 and all(
        float(r["err"]) < 1e-11 and float(r["unitary"]) < 1e-8 and float(r["rss"]) < 2048
        for r in rows
    )

    def bounds(r):
        v = lambda k: float(r[k])
        assert all(v(k) >= 0 for k in ("tail", "rounding", "cut", "weighted", "sign"))
        return np.sqrt(256 * (v("tail") + v("rounding") + v("cut")) + v("weighted")) + (
            1 + np.sqrt(2)
        ) * v("sign")

    records = load(DATA / "final/17_0.5_new.json.gz")["rows"]
    late = table(DATA / "refinement.csv")
    assert [float(r["t"]) for r in late] == [0.17, 0.18, 0.19, 0.2]
    for q in late:
        z = next(x for x in records if x["phase"] == "A" and x["t"] == float(q["t"]))
        assert abs(z["error"] - float(q["previous"])) < 1e-10
        assert abs(bounds(q) - float(q["radius"])) < 1e-12
        assert abs(float(q["raw"]) + bounds(q) + 2e-6 - float(q["upper"])) < 1e-12
    for q in table(DATA / "weighted.csv") + table(DATA / "weighted27.csv"):
        assert abs(bounds(q) + float(q["gap"]) - float(q["total"])) < 1e-12
        assert float(q["t"]) == 0.2 and float(q["rss_mib"]) < 2048
    assert float(late[-1]["raw"]) + float(q["total"]) + 2e-6 < 0.01
    recovered = load(DATA / "extra/svd.json.gz")
    assert recovered["recovery"] == digest(HERE / "recovery.py")
    assert all(len(s) == 2 for s in recovered["recovered"])


def local():
    manifests()
    diagnostics()
    secondary()
    results = []
    points = []
    jobs = list(batch.jobs())
    expected = {tuple(sorted(dict(driver=d, **r).items())) for d, r, _ in jobs}
    assert len(expected) == len(jobs) == 133
    for path in sorted(DATA.glob("*/*.json.gz")):
        if path.parent.name not in ("pairs", "series") and path.name != "svd.json.gz":
            z = load(path)
            params = {k: "" if v is None else str(v) for k, v in z["params"].items()}
            params["driver"] = "replay" if "revision" in z else "connected"
            expected.remove(tuple(sorted(params.items())))
        row, rows = analyze(path)
        results.append(row)
        points.extend(rows)
    assert not expected
    series(results)
    for n in (5, 7, 9):
        for V in (0.0, 0.5):
            assert all(
                any(
                    x["n"] == n
                    and x["V"] == V
                    and x["group"] == g
                    and x["arm"] == a
                    and x["last"] == 1.2
                    for x in results
                )
                for g, a in [
                    ("final", "new"),
                    ("grid", "new"),
                    ("grid", "4-4-16" if n == 5 else "4-6-32"),
                ]
            )
    assert all(
        any(
            x["n"] == n and x["V"] == 0.5 and x["group"] == "final" and x["verified_AB"] >= 0.01
            for x in results
        )
        for n in (5, 7, 9, 11, 13, 17, 25, 33, 65)
    )
    save(HERE / "runs.csv", results)
    save(HERE / "clocks.csv", points)
    print(
        len(results),
        "lift and short matched runs,",
        len(points),
        "operators at step/layer endpoints",
    )


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    from .bridges import audit as bridge, revised_audit
    from .transfers import audit as transfers

    local()
    ranked.audit()
    bridge.audit()
    revised_audit.revised_audit()
    transfers.audit()


if __name__ == "__main__":
    main()
