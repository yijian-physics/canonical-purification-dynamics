"""Regrade each factor, ledger and untruncated replay, including coherent steering."""

import csv, gzip, io, json, sys
from math import sqrt
from statistics import median
from ..adaptive_support_bond_lift.mesh_audit import close, cuts
from . import mesh as worker
from .mesh import m, HERE, jobs, CASES, path, mesh, sha


def verify(i, arm):
    a = json.loads(gzip.decompress(path(i, arm).read_bytes()))
    n, v, t, h = CASES[i]
    assert a["params"] == [n, v, t, h] and a["case"] == i and a["arm"] == arm
    assert a["script"] == sha(worker.__file__) and a["policy"] == sha(HERE / "frozen.sha256")
    assert 0 < a["rss"] < 2048 and a["seconds"] > 0 and a["observer"] > 0
    seq = a["seq"]
    ops = []
    for time, dt, _ in mesh(i):
        layer = m.lift.strang(n, v, dt)
        ops.extend((time, k, op, k + 1 == len(layer)) for k, op in enumerate(layer))
    assert len(seq) == a["bill"]["gates"] <= len(ops)
    assert (a["seconds"] > 180) == a["stop"]
    assert len(seq) == len(ops) or a["stop"]
    ss = cross = disp = 0.0
    previous = 0.0
    mixes = []
    count = used = 0
    steer = age = cache = memory = span = age_m = 0
    mix_cross = steer_cross = 0.0
    for idx, (r, (time, k, op, last)) in enumerate(zip(seq, ops)):
        q = r["meta"]
        w, l = q["width"], q["left"]
        assert (r["time"], r["idx"], r["op"], r["j"], r["d"], r["arg"]) == (
            time,
            k,
            op.kind,
            op.j,
            op.width,
            op.arg,
        )
        assert last == ("continuous" in r)
        assert 0 <= l <= op.j < op.j + op.width <= l + w <= n and w <= min(n - 1, 6)
        assert 0 < r["seconds"] <= r["elapsed"] <= a["seconds"] and (
            not idx or r["elapsed"] >= seq[idx - 1]["elapsed"]
        )
        assert idx + 1 == len(seq) or r["elapsed"] <= 180
        assert max(q["defect"], r["drift"], q["drift"]) < 1e-8 and q["rank"] <= 128
        if q["allowance"]:
            assert arm in ("previous", "tiers") or not q.get("sweep")
            cuts(dict(q, new_bond=r["new"]))
        else:
            assert len(q["cuts"]) == w - 1 and all(
                c["cap"] == 128 and c["rank"] == c["natural"] <= 128 for c in q["cuts"]
            )
            assert r["actual_cut"] < 1.01e-9
        close(sum(c["discard"] ** 2 for c in q["cuts"]), q["cut"])
        close(r["actual_cut"] ** 2, q["cut"] + (1 - q["norm"]) ** 2, 1e-10)
        close(r["actual_cut"], q["displacement"])
        disp += r["actual_cut"]
        assert r["gap"] <= disp + 1e-8
        assert abs(r["post"] - r["pre"]) <= r["actual_cut"] + 1e-8
        assert abs(r["uncut"] - r["post"]) <= r["gap"] + 1e-8
        assert abs(r["cross"]) <= 2 * previous * r["inc"] + 1.0e-10
        ss += r["inc"] ** 2
        cross += r["cross"]
        close(r["uncut"] ** 2, ss + cross, 1.0e-9)
        close(r["transported"], r["uncut"], 1.0e-9)
        assert r["recursion"] < 1.0e-9
        previous = r["uncut"]
        if last:
            assert abs(r["post"] - r["continuous"]) <= r["splitting"] + 1e-9
            assert abs(r["uncut"] - r["uncut_continuous"]) <= r["splitting"] + 1e-9
        if op.kind == "mix":
            mixes.append(r)
            mix_cross += r["cross"]
            assert 1 <= len(q["trials"]) <= 4 and sum(z["selected"] for z in q["trials"]) == 1
            assert all(
                z.get("reason") == "workspace" or z["estimated_bytes"] <= 1024**3
                for z in q["trials"]
            )
            assert q["r"] <= min(n - 1, 8)
            for trial in q["queries"]:
                assert (
                    q["off"]
                    <= trial["off"]
                    <= trial["left"]
                    <= op.j
                    < op.j + op.width
                    <= trial["left"] + trial["w"]
                    <= trial["off"] + trial["r"]
                    <= q["off"] + q["r"]
                    <= n
                )
                info = trial.get("response", {})
                if "projected" in info:
                    pr = info["projected"]
                    assert (
                        arm not in ("plain", "previous")
                        and len(pr) <= 9
                        and min(pr) == pr[info["picked"]]
                    )
                    assert trial["elements"] <= 4 * 4**w
                    count += 1
            assert set(map(int, r["geometry"])) == ({4, w} | {z["w"] for z in q["queries"]})
            for ci, co, loss, best in r["geometry"].values():
                close(ci - co, loss)
                assert 0 <= best and best**2 <= loss + 2e-7
            assert r["inc"] + 1.0e-7 >= r["geometry"][str(w)][3]
        elif q.get("composed"):
            assert q["sweep"] and arm not in ("nosteer", "nocarry", "previous")
            assert q["remaining"] <= q["request"] + 1e-10 and q["request"] <= 0.0050001
            assert max(q["steering"], q["physical_defect"]) <= q["defect"]
            steer += 1
            steer_cross += r["cross"]
        else:
            assert r["inc"] < 1e-8 and w == op.width and op.j == l
        if "attempt" in q:
            u, k = q["attempt"]
            assert u <= l <= l + w <= u + k <= n and k <= min(6, n - 1)
        assert q.get("scratch", 0) <= 1024**3
        cache = max(cache, q.get("moment_bytes", 0))
        assert cache <= 2048
        for side, cut, lag in q.get("moments", []):
            assert 1 <= lag <= min(idx, 16) and cut == l + w * side
            assert [side, cut] in seq[idx - lag]["meta"]["emitted"]
            age_m = max(age_m, lag)
        for side, cut in q.get("emitted", []):
            assert l <= cut - 1 + side < l + w
        if "feedback" in q:
            f = q["feedback"]
            assert f["step"] == idx and f["age"] <= (3 if arm in ("previous", "short") else 8)
            assert f["bytes"] == 16 * f["filter_rank"] ** 2 <= 16 * 4**w
            assert (
                0 <= f["saved"] <= 0.00500001 and 0 <= f["remainder"] <= f["uncompressed"] + 1.0e-9
            )
            if q.get("sweep") and f["accepted"]:
                prev = seq[idx - 1]["meta"]["feedback"]
                assert 0 < idx and arm != "nocarry"
                assert f["age"] == prev["age"] + 1 and f["source_cut"] == prev["boundary"]
                close(f["prior"], prev["saved"], 1.0e-7)
                assert f["internal"] == (l < f["source_cut"] < l + w)
                used += 1
            age = max(age, f["age"])
            memory = max(memory, f["bytes"])
            span = max(span, f["hi"] - f["lo"])
    last = seq[-1]
    assert last["time"] == t or a["stop"]
    peak = max(max(r["post"], r.get("continuous", 0.0)) for r in seq) + 2.0e-6
    out = dict(
        i=i,
        arm=arm,
        n=n,
        V=v,
        T=t,
        h=h,
        passed=peak < 0.01 and not a["stop"],
        peak=peak,
        first=next(
            (
                k
                for k, r in enumerate(seq, 1)
                if max(r["post"], r.get("continuous", 0.0)) + 2e-6 >= 0.01
            ),
            None,
        ),
        split_peak=max(r["post"] for r in seq),
        split=last["post"],
        continuous=last.get("continuous"),
        splitting=last.get("splitting"),
        splitting_peak=max(r.get("splitting", 0) for r in seq),
        gap=last["gap"],
        sum_cut=disp,
        max_cut=max(r["actual_cut"] for r in seq),
        uncut=last["uncut"],
        uncut_peak=max(r["uncut"] for r in seq),
        rss_inc=sqrt(ss),
        cross=cross,
        mix_cross=mix_cross,
        steer_cross=steer_cross,
        cross_fraction=cross / last["uncut"] ** 2 if last["uncut"] else None,
        multiplier=last["uncut"] / sqrt(ss) if ss else None,
        rec_max=max(r["recursion"] for r in seq),
        seconds=a["seconds"],
        observer=a["observer"],
        rss=a["rss"],
        stop=a["stop"],
        gates=len(seq),
        mix=len(mixes),
        carry=used,
        moments=count,
        steer=steer,
        age=age,
        cache_age=age_m,
        filter_bytes=memory,
        cache_bytes=cache,
        reach=span,
        defect=max(r["meta"]["defect"] for r in seq),
        stored=a["bill"]["max_bond"],
        temporary=a["bill"]["work_bond"],
        scratch=a["bill"]["estimated_peak"],
        max_inc=max(r["inc"] for r in seq),
    )
    for name in ("fixed", "selected"):
        losses = [
            max(0.0, r["geometry"]["4" if name == "fixed" else str(r["meta"]["width"])][2])
            for r in mixes
        ]
        out.update(
            {
                name + "_max": max(losses),
                name + "_sum": sum(losses),
                name + "_sqrt_sum": sum(map(sqrt, losses)),
            }
        )
    return out


def audit(write=False):
    lookup = {}
    for i, arm in jobs():
        assert (i, arm) not in lookup
        try:
            r = verify(i, arm)
        except Exception:
            print("Error on", i, arm)
            raise
        lookup[i, arm] = r
    rows = list(lookup.values())
    assert len(rows) == 48 and lookup[0, "sweep"]["mix"] == 320
    for r in rows:
        ref = lookup[r["i"], "sweep"]
        for k in ("fixed_max", "fixed_sum", "fixed_sqrt_sum", "gates", "mix", "splitting_peak"):
            close(r[k], ref[k])
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    target = HERE / "mesh.csv"
    if write:
        target.write_text(buf.getvalue())
    else:
        assert target.read_text() == buf.getvalue()
    held = lambda arm: [lookup[i, arm] for i in range(18, 24)]
    pairs = list(zip(held("sweep"), held("previous")))
    criteria = dict(
        complete=not any(r["stop"] for r in rows),
        holdouts=all(a["passed"] for a, b in pairs),
        replay=all(a["uncut"] < b["uncut"] for a, b in pairs),
        cross=median(abs(a["cross"]) for a, b in pairs) < median(abs(b["cross"]) for a, b in pairs),
    )
    print("Mesh", len(rows), sum(r["gates"] for r in rows), criteria)
    return criteria, lookup


if __name__ == "__main__":
    audit("--write" in sys.argv)
