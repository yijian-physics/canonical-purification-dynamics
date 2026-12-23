"""Recompute path grades and the signed drift identity from every physical factor."""

import csv, gzip, json, io, sys
from math import sqrt
from . import mesh as driver
from .mesh import CASES, path, mesh, sha, HERE, m
from ..adaptive_support_bond_lift.solver import TIERS
from ..adaptive_support_bond_lift import mesh as published
from statistics import median


def close(a, b, tol=1e-8):
    assert abs(a - b) < tol, (a, b)


def cuts(r):
    assert r["new_bond"] <= min(128, r["rank"])
    assert len(r["cuts"]) == r["width"] - 1
    assert r["new_bond"] == max([1] + [c["rank"] for c in r["cuts"]])
    dd = 0.0
    for i, c in enumerate(r["cuts"]):
        room = sqrt(max(0, r["allowance"] ** 2 - dd) / (len(r["cuts"]) - i))
        close(room, c["allowance"])
        assert all(x >= y for x, y in zip(c["tails"], c["tails"][1:]))
        proposed = next((k for k, t in zip(TIERS, c["tails"]) if t <= room), 128)
        assert c["cap"] == proposed
        assert c["rank"] == min(c["natural"], proposed) <= c["full"]
        if c["rank"] == proposed:
            close(c["discard"], c["tails"][TIERS.index(proposed)])
        dd += c["discard"] ** 2
    close(r["cut"], dd)
    close(r["displacement"] ** 2, dd + (1 - r["norm"]) ** 2)


def verify(i, arm, geometry="auto"):
    a = json.load(gzip.open(path(i, arm, geometry)))
    n, v, t, h = CASES[i]
    assert a["params"] == list(CASES[i]) and a["case"] == i
    if arm == "adaptive" and geometry == "auto" and i < 10:
        assert a["arm"] == "joint" and a["source"] == sha(published.__file__)
        assert a["freeze"] == sha(published.HERE / "frozen.sha256")
    else:
        assert a["arm"] == arm and a["geometry"] == geometry
        assert a["source"] == sha(driver.__file__) and a["freeze"] == sha(HERE / "frozen.sha256")
    assert a["rss"] < 2048 and 0 < a["seconds"] <= 180 and a["observer"] > 0
    seq = a["sequence"]
    steps = []
    for time, dt, _ in mesh(i):
        ops = m.lift.strang(n, v, dt)
        steps.extend((time, k, op, k + 1 == len(ops)) for k, op in enumerate(ops))
    assert len(seq) == len(steps) == a["bill"]["gates"]
    disp = cross = ss = 0.0
    age = reach = 0
    prev = None
    mixes = []
    for idx, (r, (time, k, op, last)) in enumerate(zip(seq, steps)):
        assert r["time"] == time and r["idx"] == k and last == ("continuous" in r)
        assert r["j"] == op.j and r["d"] == op.width and r["kind"] == op.kind
        close(r["arg"], op.arg)
        assert max(r["defect"], r["drift"], r["norm_drift"]) < 1e-8
        assert r["seconds"] > 0 and r["elapsed"] >= r["seconds"]
        if geometry == "nocut":
            assert r["actual_cut"] < 1e-9 and all(
                c["cap"] == 128 and c["rank"] == c["natural"] for c in r["cuts"]
            )
        else:
            cuts(r)
        if "transported" in r:
            close(r["uncut"], r["transported"], 1e-9)
            assert r["recursion"] < 1e-9
        if last:
            assert abs(r["uncut_cont"] - r["uncut"]) <= r["splitting"] + 1e-8
        assert r["rank"] <= 128
        disp += r["displacement"]
        cross += r["cross"]
        ss += r["inc"] ** 2
        close(r["uncut"] ** 2, ss + cross)
        close(r["displacement"], r["actual_cut"])
        assert abs(r["pre"] - r["post"]) <= r["actual_cut"] + 1e-9
        assert abs(r["post"] - r["uncut"]) <= r["gap"] + 1e-9 <= disp + 1e-8
        if last:
            assert abs(r["post"] - r["continuous"]) <= r["splitting"] + 1e-9
        if op.kind != "mix":
            assert r["inc"] < 1e-8 and r["width"] == op.width
            prev = None
            continue
        mixes.append(r)
        w = r["width"]
        j, l = op.j, r["left"]
        qs = r["queries"]
        o = min(q["off"] for q in qs)
        end = max(q["off"] + q["r"] for q in qs)
        assert 0 <= o == r["off"] and end - o == r["r"] <= min(8, n - 1)
        for q in qs:
            assert (
                o
                <= q["off"]
                <= q["left"]
                <= j
                < j + op.width
                <= q["left"] + q["w"]
                <= q["off"] + q["r"]
                <= end
                <= n
            )
            assert q["w"] in (4, 6) and q.get("defect", 0) < 1e-8
        assert {4, w} | {q["w"] for q in qs} == set(map(int, r["geo"]))
        for ci, co, L, d in r["geo"].values():
            close(ci - co, L)
            assert d >= 0 and d**2 <= L + 2e-7
        assert r["inc"] + 1e-8 >= r["geo"][str(w)][3]
        if geometry == "fixed":
            assert r["chosen_r"] == w == 6
        if "trials" in r:
            trials = r["trials"]
            assert 1 <= len(trials) <= 4 and sum(q["selected"] for q in trials) == 1
            assert all(
                q["estimated_bytes"] <= 1024**3 or q["reason"] == "workspace" for q in trials
            )
        f = r["feedback"]
        assert f["step"] == idx and f["age"] <= 3
        assert f["bytes"] <= 16 * 4**w
        if arm in ("joint", "drift", "instant"):
            assert f["filter_rank"] <= min(32, 2**w) and f["bytes"] == 16 * f["filter_rank"] ** 2
            assert f["saved"] <= 0.0050001 and f["remainder"] <= f["uncompressed"] + 1e-11
            close(f["saved"], r.get("estimate", 0.0), 1e-8)
            assert 0 <= f.get("request", 0) <= 0.0020001
            if f.get("accepted"):
                assert f["residual"] < f["request"] and f["effective_defect"] < 1e-8
            if "internal" in f:
                assert prev and f["transported_rank"] == prev["filter_rank"]
                close(f["prior"], prev["saved"], 1e-7)
                cut = prev["boundary"]
                assert l <= cut <= l + w and f["internal"] == (l < cut < l + w)
                assert (j < cut) == (prev["end"] - 1 < cut)
            if arm == "instant":
                assert f["saved"] == 0.0 and f.get("prior", 0) == 0.0
        if arm == "none":
            assert f["age"] == 0 and not f["accepted"]
        if r.get("cos") is not None:
            assert abs(r["cos"]) <= 1.0000001
            close(r["dot"], r["estimate"] * r["post"] * r["cos"], 1e-10)
        if (
            prev
            and arm != "none"
            and prev["age"] < 3
            and min(prev["end"], l + w) > max(prev["left"], l)
        ):
            o = min(o, prev["lo"])
            end = max(end, prev["hi"])
            assert f["age"] == 1 + prev["age"]
        else:
            assert f["age"] == 0
        assert (o, end) == (f["lo"], f["hi"])
        prev = dict(f, left=l, end=l + w)
        age = max(age, f["age"])
        reach = max(reach, end - o)
    peak = max(max(r["post"], r.get("continuous", 0)) for r in seq) + 2e-6
    assert seq[-1]["time"] == t
    out = dict(
        i=i,
        geometry=geometry,
        cross_fraction=cross / seq[-1]["uncut"] ** 2 if seq[-1]["uncut"] else None,
        ratio=seq[-1]["uncut"] / sqrt(ss) if ss else None,
        rec_max=max(r.get("recursion", 0.0) for r in seq) if "recursion" in seq[0] else None,
        uncut_peak=max(r["uncut"] for r in seq),
        peak_split=max(r["post"] for r in seq),
        accepts=a["bill"]["feedback_accept"],
        memory=max(r["feedback"]["bytes"] for r in mixes),
        transferred=sum(r["feedback"].get("internal", False) for r in mixes),
        rank_memory=max(r["feedback"].get("filter_rank", 0) for r in mixes),
        scratch=a["bill"]["estimated_peak"],
        setup=a["setup"],
        n=n,
        V=v,
        T=t,
        h=h,
        arm=arm,
        factors=len(seq),
        mix=len(mixes),
        seconds=a["seconds"],
        observer=a["observer"],
        rss=a["rss"],
        peak=peak,
        passed=peak < 0.01,
        first=next(
            (
                k
                for k, r in enumerate(seq, 1)
                if max(r["post"], r.get("continuous", 0)) + 2e-6 >= 0.01
            ),
            None,
        ),
        split=seq[-1]["post"],
        continuous=seq[-1]["continuous"],
        splitting=seq[-1]["splitting"],
        uncut=seq[-1]["uncut"],
        gap=seq[-1]["gap"],
        sum_cut=disp,
        max_cut=max(r["displacement"] for r in seq),
        cross=cross,
        rss_inc=sqrt(ss),
        max_inc=max(r["inc"] for r in seq),
        max_age=age,
        reach=reach,
        w6=sum(r["width"] == 6 for r in mixes),
        r6=sum(r["chosen_r"] == 6 for r in mixes),
        retries=sum(len(r.get("trials", [0])) - 1 for r in mixes),
        new=max(r["new_bond"] for r in seq),
        stored=a["bill"]["max_bond"],
        temporary=a["bill"]["work_bond"],
    )
    for group in ("fixed", "chosen"):
        vals = [max(0.0, r["geo"]["4" if group == "fixed" else str(r["width"])][2]) for r in mixes]
        out.update(
            {
                group + "_max": max(vals),
                group + "_sum": sum(vals),
                group + "_sum_sqrt": sum(map(sqrt, vals)),
            }
        )
    for key in ("cos", "tcos"):
        val = [r[key] for r in mixes if r.get(key) is not None and r["estimate"] > 1e-9]
        out.update(
            {
                key + "_n": len(val),
                key + "_median": median(val) if val else None,
                key + "_positive": sum(x > 0 for x in val),
            }
        )
    carried = [
        r["cos"]
        for r, q in zip(seq, seq[1:])
        if q.get("feedback", {}).get("internal", False)
        and r.get("cos") is not None
        and r["estimate"] > 1e-9
    ]
    out.update(
        entering_n=len(carried),
        entering_median=median(carried) if carried else None,
        entering_positive=sum(x > 0 for x in carried),
    )
    return out


def compare(records):
    out = {}
    for geometry in ["fixed", "auto"]:
        lookup = {(r["i"], r["arm"]): r for r in records if r["geometry"] == geometry}
        result = {}
        for reference in ("adaptive", "predict", "drift"):
            result[reference] = {}
            for key in (
                "split",
                "peak",
                "continuous",
                "uncut",
                "rss_inc",
                "ratio",
                "max_inc",
                "seconds",
            ):
                ratios = [
                    lookup[i, "joint"][key] / lookup[i, reference][key] for i in range(10, 16)
                ]
                result[reference][key] = dict(
                    n=len(ratios),
                    improve=sum(q < 1 for q in ratios),
                    ratio=[min(ratios), median(ratios), max(ratios)],
                )
        for arm in driver.ARMS:
            panel = [lookup[i, arm] for i in range(10, 16)]
            result[arm + "_summary"] = dict(
                passed=sum(r["passed"] for r in panel),
                **{
                    k: median(r[k] for r in panel)
                    for k in [
                        "ratio",
                        "cross_fraction",
                        "cross",
                        "uncut",
                        "continuous",
                        "peak",
                        "rss_inc",
                        "split",
                        "cos_median",
                    ]
                },
                transfer_n=sum(r["entering_n"] for r in panel),
                positive=sum(r["entering_positive"] for r in panel),
            )
        out[geometry] = result
    fixed, auto = out["fixed"], out["auto"]

    def success(arm, limit):
        f = fixed[arm]["split"]
        return f["improve"] >= 4 and f["ratio"][1] <= limit and auto[arm]["split"]["ratio"][1] < 1

    out["criteria"] = dict(
        baseline=success("adaptive", 0.9),
        feedback=success("predict", 0.95),
        peak=auto["joint_summary"]["peak"] <= auto["adaptive_summary"]["peak"],
    )
    out["passed"] = all(out["criteria"].values())
    return out


def audit(write=False):
    records = []
    seen = {}
    jobs = [(i, "adaptive", "auto") for i in range(10)] + list(driver.jobs())
    assert len(jobs) == len(set(jobs))
    for i, arm, geo in jobs:
        r = verify(i, arm, geo)
        a = seen.setdefault(i, r)
        for key in ("fixed_max", "fixed_sum", "fixed_sum_sqrt", "splitting", "factors", "mix"):
            close(a[key], r[key])
        if i == 0:
            assert r["mix"] == 320
        records.append(r)
    with (published.HERE / "mesh.csv").open() as f:
        old = [r for r in csv.DictReader(f) if r["arm"] == "joint"]
    assert len(old) == 10
    for k, r in enumerate(old):
        for name in ("split", "continuous", "splitting", "uncut", "rss_inc", "peak"):
            close(float(r[name]), records[k][name], 1e-5)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    result = compare(records)
    for path0, data in [
        (HERE / "mesh.csv", buf.getvalue()),
        (HERE / "paths.json", json.dumps(result, allow_nan=False, sort_keys=True, indent=1) + "\n"),
    ]:
        if write:
            path0.write_text(data)
        else:
            assert path0.read_text() == data
    print("Spin audit", len(records), sum(r["factors"] for r in records), result["criteria"])
    return result


if __name__ == "__main__":
    print(audit("--write" in sys.argv)["passed"])
