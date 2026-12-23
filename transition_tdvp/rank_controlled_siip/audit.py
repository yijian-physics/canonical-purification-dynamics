"""Reconstruct the physical pass/fail inventory and paired comparisons."""

from dataclasses import asdict
import gzip
import json
from pathlib import Path
from statistics import median
import numpy as np
from ..adaptive_spatial_siip import crossing_audit as old, transfer_runs as tr
from ..adaptive_spatial_siip.crossing import save
from ..scaling_adaptive_siip import cross, cross_audit, transfer
from ..compact_siip import ranked, scaling
from . import run, trials, precision

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
KEEP = (0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 12)
ALG = {"base": scaling, "new": ranked}
read = old.read


def sources(files, alg):
    assert alg.__name__.replace(".", "/") + ".py" in files
    for name, h in files.items():
        p = (ROOT / name).resolve()
        assert p.is_relative_to(ROOT) and p.suffix == ".py" and cross.digest(p) == h, name


def freeze():
    assert __debug__
    for line in (HERE / "frozen.sha256").read_text().splitlines():
        h, p = line.split()
        assert cross.digest(ROOT / p) == h, p
    assert asdict(ranked.Policy()) == json.loads((HERE / "policy.json").read_text())


def gz(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def resources(calls, rss):
    keys = (
        "solve_s",
        "source_s",
        "opening_s",
        "retract_s",
        "setup_s",
        "iterations",
        "matvecs",
        "rank_retries",
        "retries",
        "observer_s",
    )
    data = {k: sum(c.get(k, 0) or 0 for c in calls) for k in keys}
    a = sum(c.get("kernel_s") or c.get("action_s", 0) or 0 for c in calls)
    measured = sum((c.get("action_count") or c.get("matvecs", 0)) or 0 for c in calls)
    return dict(
        **data,
        measured_actions=measured,
        rss=rss,
        action_s=a,
        ms_per_action=1000 * a / measured if measured else "",
        work=max(c["work_rank"] for c in calls),
        stored=max(c["max_rank"] for c in calls),
    )


def check_transfer(r, spec, alg, factor=1):
    s = r["info"]
    pts = r["rows"]
    assert s["solver_module"] == alg.__name__ and s["budget_s"] == spec["seconds"] * factor
    assert s["rss_mib"] <= s["limit_mib"] == 2048 and s["conversion_error"] < 1.0e-12
    assert len(pts) == s["steps"] + 1 and pts[0]["t"] == spec["clocks"][0] == r["submitted"]["t"]
    assert s["reached"] == pts[-1]["t"] <= spec["end"] and all(
        a["t"] < b["t"] for a, b in zip(pts, pts[1:])
    )
    assert (
        abs(
            s["total_s"]
            - sum(s[k] for k in ("prepare_s", "conversion_s", "generator_s", "driver_s"))
        )
        < 1.0e-8
    )
    assert 0 < s["seconds"] <= s["driver_s"] + 1e-8 and s["observer_s"] > 0
    for i, p in enumerate(pts):
        assert p["checkpoint"] == (p["t"] in spec["clocks"])
        assert (
            p["bond"] == max(p["ranks"]) <= s["max_rank"] <= 80 and len(p["ranks"]) == spec["n"] - 1
        )
        assert (
            len(bytes.fromhex(p["fingerprint"])) == 32
            and min(p["radius"], p["error"], p["skew"], p["norm_drift"]) >= 0
        )
        raw = max(p["error"], 0 if i else r["submitted"]["error"])
        assert abs(p["upper"] - raw - p["radius"] - 2e-6) < 1.0e-14
        if i:
            assert p["step_max_rank"] == p["bond"] and p["step_forces"] <= s["forces"]
            assert pts[i - 1].get("step_forces", 0) <= p["step_forces"]
    assert pts[0]["radius"] == r["submitted"].get("radius", 0.0)
    check = [p["t"] for p in pts if p["checkpoint"]]
    assert check == [t for t in spec["clocks"] if t <= s["reached"]]
    complete = check == spec["clocks"]
    assert complete == s["complete"] == (s["status"] == "complete")
    worst = max(pts, key=lambda p: p["upper"])
    passed = complete and worst["upper"] < 0.01
    assert worst["upper"] == s["peak_upper"] and worst["t"] == s["peak_t"] and s["passed"] == passed
    assert sum(f["iterations"] for f in s["details"]) == s["iterations"]
    assert sum(f["matvecs"] for f in s["details"]) <= s["matvecs"]
    return dict(
        passed=passed,
        status=s["status"],
        upper=worst["upper"],
        worst=worst["t"],
        radius=worst["radius"],
        raw=max([r["submitted"]["error"]] + [p["error"] for p in pts]),
        time=s["total_s"],
        budget=s["budget_s"],
        reached=s["reached"],
        steps=s["steps"],
        **resources([s], s["rss_mib"]),
    )


def transfers(root, partial=False):
    rows = []
    specs = tr.predeclared()
    for name in run.GROUPS["transfer"]:
        group, j = name.split("_")
        i = int(j)
        spec = specs[group][i]
        retained = group == "direct" or i in KEEP
        pair = []
        for factor in (1, 2):
            paths = [
                root / arm / ("twice" if factor == 2 else "") / "candidate" / (name + ".json.gz")
                for arm in ALG
            ]
            if factor == 2 and not any(p.exists() for p in paths):
                break
            for (arm, alg), p in zip(ALG.items(), paths):
                if partial and not p.exists():
                    continue
                r = gz(p)
                assert (
                    r["group"] == group
                    and r["spec"] == dict(spec, seconds=spec["seconds"] * factor)
                    and r["policy"] == vars(alg.Policy())
                )
                assert r["driver"] == cross.digest(Path(transfer.__file__))
                sources(r["hashes"], alg)
                m = check_transfer(r, spec, alg, factor)
                pair.append(
                    dict(
                        case=name,
                        family=spec["family"],
                        n=spec["n"],
                        prep=spec["prep"],
                        gamma=spec["gamma"],
                        arm=arm,
                        factor=factor,
                        input=r["info"]["input_hash"],
                        **m,
                    )
                )
        if not partial:
            assert len(set(x["input"] for x in pair)) == 1
            if retained:
                if any(x["status"] == "budget" for x in pair[:2]):
                    assert len(pair) == 4
                assert all(x["passed"] for x in pair[-2:]), name
        rows.extend(pair)
    if not partial:
        save(HERE / "transfers.csv", rows)
    return rows


def physical(path, n, v, mode):
    (s,) = read(path, "summary.csv")
    calls = read(path, "calls.csv.gz")
    pts = read(path, "steps.csv.gz")
    assert s["n"] == n and s["V"] == v and s["mode"] == mode
    assert len(pts) == sum(x["accepted"] + 1 for x in calls) + sum(x["det"] for x in pts)
    assert all(x["error"] >= 0 and x["delta"] >= 2e-6 for x in pts)
    assert all(x["delta"] == 2e-6 for x in pts if n <= 9 or v == 0)
    cross_audit.signed(pts)
    worst = max(pts, key=lambda x: x["error"] + x["delta"])
    assert s["upper"] == worst["error"] + worst["delta"] and s["peak"] == max(
        x["error"] for x in pts
    )
    assert s["bond"] == max(x["bond"] for x in pts) <= 80
    a = [x for x in pts if x["phase"] == "A"]
    b = [x for x in pts if x["phase"] == "B"]
    assert a[0]["t"] == 0.0 and a[-1]["t"] == s["reached"]
    assert all(x["t"] < y["t"] for x, y in zip(a, a[1:]))
    assert [x["t"] for x in a if x["t"] in old.TIMES] == [t for t in old.TIMES if t <= s["reached"]]
    assert s["a_peak"] == max(x["error"] for x in a)
    assert s["b_peak"] == max((x["error"] for x in b), default="")
    assert all(sum(x[k] for x in calls) == s[k] for k in ("iterations", "forces", "retries"))
    # Include layer input copies, measured separately from the per-channel callbacks.
    overhead = s["total_s"] - sum(x["measured_s"] for x in calls)
    assert -1.0e-6 <= overhead < max(0.1, 0.001 * s["total_s"]), overhead
    complete = s["status"] == "complete"
    if complete:
        assert s["reached"] == s["until"]
        if mode in ("long", "stress"):
            assert not b
        else:
            assert s["layers"] == 12 and len(calls) == 1 + 12 * (n // 2)
            layers = read(path, "layers.csv")
            assert [x["t"] for x in layers] == list(old.TIMES)
            for layer in layers:
                t = layer["t"]
                batch = [x for x in b if x["t"] == t]
                assert [x["k"] for x in batch if x["final"]] == list(range(n // 2))
                assert layer["peak"] == max(x["error"] for x in batch)
                for j in range(n // 2):
                    step = [x for x in batch if x["k"] == j]
                    assert step[0]["u"] == 0 and step[-1]["final"] == 1
                    assert sum(x["det"] for x in step) == int(t > old.TC)
                    end, _ = cross.crossing.exposure(t, s["half_mix"])
                    assert abs(step[-1]["u"] - end) < 1.0e-11
                    assert all(x["u"] < y["u"] or y["det"] for x, y in zip(step, step[1:]))
    assert s["passed"] == str(complete and s["upper"] < 0.01)
    assert s["rss_mib"] <= 2048
    return dict(
        time=s["total_s"],
        budget=s["seconds_budget"],
        passed=s["passed"] == "True",
        upper=s["upper"],
        raw=s["peak"],
        worst=worst["t"],
        radius=worst["delta"] - 2e-6,
        phase=worst["phase"],
        status=s["status"],
        reached=s["reached"],
        steps=s["accepted"],
        A=s["a_s"],
        B=s["b_s"],
        A_raw=s["a_peak"],
        B_raw=s["b_peak"],
        layers=s["layers"],
        **resources(calls, s["rss_mib"]),
    ), pts


def paired():
    results = []
    for job in trials.jobs():
        case, arm, i, opts = job
        path = trials.path(case, arm, i)
        meta = json.loads((path / "meta.json").read_text())
        alg = scaling if arm == "base" else ranked
        assert meta["job"] == list(job) and meta["base"] == run.PIN
        assert meta["driver"] == cross.digest(Path(trials.__file__)) and meta[
            "transfer"
        ] == cross.digest(Path(transfer.__file__))
        sources(meta["files"], alg)
        assert meta["policy"] == vars(alg.Policy(**opts)) and meta["solver"] == alg.__name__
        if case == "pair":
            r = gz(path / "run.json.gz")
            row = check_transfer(r, tr.predeclared()["scale"][1], alg)
            row["input"] = r["info"]["input_hash"]
        else:
            row, _ = physical(path, 7, 0.5, "trial")
            assert row["budget"] == 360
        assert row["passed"] and row["status"] == "complete"
        results.append(dict(case=case, arm=arm, rep=i, **row))
    assert len({r["input"] for r in results if r["case"] == "pair"}) == 1
    save(HERE / "components.csv", results)
    pairs = []
    for case in ("pair", "seven"):
        speed = []
        for i in range(3):
            a, b = [
                next(r for r in results if r["case"] == case and r["arm"] == arm and r["rep"] == i)
                for arm in ALG
            ]
            speed.append(a["time"] / b["time"])
            pairs.append(dict(case=case, rep=i, speed=speed[-1], rss_drop=1 - b["rss"] / a["rss"]))
        print(case, "matched", speed, median(speed))
    save(HERE / "ratios.csv", pairs)
    return pairs


def crossings(root, partial=False):
    results = []
    joins = []
    cases = dict(cross.cases())
    cases[f"rotated_{run.HOLD}"] = dict(seed=run.HOLD, seconds=180.0)
    for case, opts in cases.items():
        for arm, alg in ALG.items():
            output = root / arm
            path = cross.folder(output, case)
            if partial and not (path / "run.json").exists():
                continue
            data = cross_audit.provenance(path, "candidate", case, opts, alg)
            if case in ("halfmix", "pair"):
                cross_audit.controls(output, case, data)
                continue
            if case.startswith("rotated"):
                cross_audit.rotated(path, opts["seed"])
                (s,) = read(path, "summary.csv")
                row = dict(
                    n=7,
                    raw=s["peak"],
                    upper=s["upper"],
                    radius=0.0,
                    worst=s["peak_t"],
                    time=s["total_s"],
                    rss=s["rss_mib"],
                    stored=s["max_rank"],
                    work=s["work_rank"],
                    status=s["status"],
                    passed=True,
                    reached=1.2,
                )
            else:
                n, v, mode = opts["n"], opts["V"], opts["mode"]
                row, pts = physical(path, n, v, mode)
                row.update(n=n, V=v)
                assert row["budget"] == opts["seconds"] and data["evolve"] == 1
                assert row["passed"] or mode == "stress", (arm, case)
                if opts["join_repeats"]:
                    probes = old.audit_probe(path, n, v, pts, True)
                    if mode == "primary":
                        for t in [0.001, old.TC]:
                            for method in ("candidate", "product", "lift"):
                                isolated = [
                                    p
                                    for p in probes
                                    if p["t"] == t
                                    and p["mode"] == "isolated"
                                    and p["method"] == method
                                ]
                                own = [
                                    p
                                    for p in probes
                                    if p["t"] == t and p["mode"] == "own" and p["method"] == method
                                ]
                                p = own[0]
                                joins.append(
                                    dict(
                                        arm=arm,
                                        n=n,
                                        V=v,
                                        t=t,
                                        method=method,
                                        loss=p["loss"],
                                        optimum=p["optimum"],
                                        isolated=max(q["peak"] for q in isolated),
                                        own=max(q["peak"] for q in own),
                                        final=max(q["final"] for q in own),
                                        prep_upper=p["prep_upper"],
                                        total_upper=max(
                                            p["prep_upper"], max(q["peak"] for q in own) + 4e-6
                                        ),
                                        prep_s=p["prep_s"],
                                        join_s=median(q["add_s"] for q in own),
                                        min_s=min(q["add_s"] for q in own),
                                        max_s=max(q["add_s"] for q in own),
                                    )
                                )
                f = path / "forces.csv.gz"
                if f.exists():
                    logs = read(path, "calls.csv.gz")
                    eq = read(path, "forces.csv.gz")
                    assert len(eq) == sum(c.get("corrected", 0) or 0 for c in logs)
                    assert sum(x["iterations"] for x in eq) == row["iterations"]
            results.append(dict(case=case, arm=arm, **row))
    if not partial:
        assert len(joins) == 48
        save(HERE / "crossings.csv", results)
        save(HERE / "bridges.csv", joins)
    return results


def extend(root, n, name):
    data = []
    for arm, alg in ALG.items():
        p = root / arm / name
        meta = json.loads((p / "run.json").read_text())
        sources(meta["files"], alg)
        assert meta["solver"] == alg.__name__ and meta["rss"] < 2048
        assert json.loads((p / "policy.json").read_text()) == vars(alg.Policy())
        row, pts = physical(p, n, 0.5, "extension")
        assert row["budget"] == 180 and all(
            x["quality"]
            in (("dense Taylor",) if n == 11 else ("prefix", "trajectory", "coupled Taylor"))
            for x in pts
        )
        data.append(dict(arm=arm, **row))
    save(HERE / (name + ".csv"), data)


def prefixes():
    from .bath.phase import radius

    refined = {r["digest"]: r for r in read(HERE / "reference/data", "endpoints.csv")}
    records = []
    for arm in ("base", "new", "8", "16"):
        for n in [17] if arm.isdigit() else [17, 33, 65]:
            rows = read(precision.DATA, f"{arm}_{n}.csv")
            good = True
            for r in rows:
                if arm.isdigit() and r["digest"] in refined:
                    tighter = refined[r["digest"]]
                    assert int(tighter["cap"]) == int(arm) and tighter["t"] == r["t"]
                    if tighter["radius"] < r["radius"]:
                        r.update(
                            primary_radius=r["radius"],
                            raw=tighter["raw"],
                            radius=tighter["radius"],
                            method="weighted Taylor",
                        )
                if n > 17 and r["t"] <= 0.2:
                    r["primary_radius"] = r["radius"]
                    r["radius"] = min(radius(n, r["t"]), r["radius"])
                    r["method"] = "split, tightened"
                hi = r["raw"] + r["radius"] + r["guard"]
                lo = max(0, r["raw"] - r["radius"] - r["guard"])
                good = good and hi < 0.01
                r.update(
                    prefix=int(good),
                    lower=lo,
                    upper=hi,
                    status="pass" if hi < 0.01 else ("loss" if lo >= 0.01 else "uncertain"),
                )
                records.append(r)
    save(HERE / "prefixes.csv", records)


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    from .kernels import audit as kernels
    from .bath import audit as bath
    from .reference import verify

    freeze()
    results = transfers(HERE)
    crossings(HERE)
    extend(HERE, 11, "eleven")
    extend(HERE, 13, "thirteen")
    pairs = paired()
    precision.audit()
    prefixes()
    verify.audit()
    kernels.audit()
    bath.audit()
    fresh = {
        arm: {r["case"] for r in results if r["arm"] == arm and r["factor"] == 1 and r["passed"]}
        for arm in ALG
    }
    improved = (
        fresh["new"] - {f"direct_{i:02d}" for i in range(6)} - {f"scale_{i:02d}" for i in KEEP}
    )
    speed = max(
        median(p["speed"] for p in pairs if p["case"] == case) for case in ["pair", "seven"]
    )
    assert improved or speed >= 1.25
    print(
        "Passed at primary budgets",
        {a: len(b) for a, b in fresh.items()},
        "additional prior misses",
        sorted(improved),
    )


if __name__ == "__main__":
    main()
