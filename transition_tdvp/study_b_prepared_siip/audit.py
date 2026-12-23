"""Recompute costs and grades from cold jobs, without running a solver."""

import gzip, json, csv, io, sys, hashlib, re
from pathlib import Path
from functools import lru_cache
from statistics import median
import numpy as np
from .driver import HERE, GUARD, exposure, probability, INDEX
from . import large
from .large import guess, certificate
from .paired import PAIRS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def close(a, b):
    assert abs(a - b) < 1.0e-10, (a, b)


def sources():
    for manifest in ["plan", "frozen"]:
        for s in (HERE / (manifest + ".sha256")).read_text().splitlines():
            h, path = s.split()
            assert sha(path) == h, path


@lru_cache(None)
def meta(key):
    if not key.startswith("big"):
        return json.loads(INDEX.read_text())[key]
    typ, n, v, k = re.fullmatch(r"big([sl])(\d+)v([0-9.]+)k(\d+)", key).groups()
    n = int(n)
    v = float(v)
    t = large.model.TIMES[int(k)]
    done = int(typ == "s")
    row = (guess if n > 15 else large).record(n, v, t)
    m = row.get("maps", [dict(j=j) for j in range(0, n - 1, 2)])
    if n in [17, 25, 33]:
        with (HERE / "large/loss.csv").open() as f:
            for a in csv.DictReader(f):
                if int(a["n"]) == n and int(a["k"]) == int(k) and float(a["v"]) == v:
                    m[int(a["j"]) // 2]["lower" + a["width"]] = float(a["lower"])
        assert m[1]["lower6"] > 0.1
    return dict(
        n=n,
        v=v,
        t=t,
        j=done * 2,
        d=3,
        kind="second" if done else "layer",
        p=row["p"],
        hash=row["states"][done]["hash"],
        maps=m[1:2] if done else m,
        states=row["states"],
    )


def stats(s):
    parts = s.get("attempts", []) + [s]
    if s.get("redo"):
        parts.append(s["trial"])

    def total(k):
        return sum(t.get(k, 0) for t in parts)

    def peak(k):
        return max(t.get(k, 0) for t in parts)

    ds = [d for t in parts for d in t.get("details", [])]
    return dict(
        backend=s.get("backend", "none"),
        mv=total("matvecs"),
        forces=total("forces"),
        iterations=total("iterations"),
        retries=total("retries") + len(parts) - 1,
        fallback=total("fallbacks"),
        rank_retries=total("rank_retries"),
        work=peak("work_rank"),
        cache=peak("real_cache") + peak("tile_cache"),
        temp=peak("scratch_bytes"),
        compression=peak("compression"),
        residual=peak("max_res"),
        shift=s["pre_cuts"][-1]["shift"] if s.get("pre_cuts") else s.get("shift", 0.0),
        pre_rank=s["pre_cuts"][-1]["pre_rank"] if s.get("pre_cuts") else s.get("pre_rank", 0),
        pre_tries=len(s.get("pre_cuts", [])),
        chosen=s.get("chosen_cap"),
        local=(s.get("local_checks") or [None])[-1],
        update_cut=max([d.get("update_cut", 0.0) for d in ds] + [0]),
        velocity=max([d.get("work", 0) for d in ds] + [s.get("velocity_bond", 0)]),
        update_rank=max([d.get("update_rank", 0) for d in ds] + [0]),
        **{
            k: total(k)
            for k in ["setup_s", "source_s", "solve_s", "action_s", "retract_s", "pre", "check_s"]
        },
    )


def signed(n, js, events):
    scores = []
    for k, z in enumerate(events):
        assert min(z["raw"], z["radius"]) >= 0 and z["storage"] > 0
        close(z["upper"], z["raw"] + z["radius"] + GUARD)
        if "herm" in z:
            assert z["herm"] < 1.0e-8
        eps = z["radius"]
        if z.get("estimated"):
            assert n >= 17 and z["p"] in (0.0, 0.5)
            done = js[0] // 2 + k
            if not k:
                assert z["role"] == "input" and z["p"] == 0.0 and z["raw"] == 0.0
            else:
                assert z["role"] == "mix" and z["p"] == 0.5 and z["j"] // 2 + 1 == done
            if n == 17 and (HERE / "large" / "sectors" / f"k{done}.json").exists():
                eps = certificate.radius(done)
            else:
                eps = None
        scores.append(
            (None, None) if eps is None else (z["raw"] + eps + GUARD, z["raw"] - eps - GUARD)
        )
    return scores


def grade(file, r=None):
    if r is None:
        r = read(file)
    key, arm, calls, events = r["key"], r["arm"], r["calls"], r["records"]
    path = str(file.relative_to(HERE / "runs"))[:-8]
    folder = path.split("/")[0]
    q = meta(key)
    n = q["n"]
    layer = q["kind"] == "layer"
    js = [m["j"] for m in q["maps"]]
    assert js == (list(range(0, n - 1, 2)) if layer else [q["j"]])
    assert q["hash"] == r["input"] and 0 < r["rss"] <= r["worker_rss"] < 2048
    if (
        folder
        in ("main", "blind", "paired", "budget48", "budget54", "third", "twin", "cap40", "cap64")
        and arm == "projected"
    ):
        assert all(len(e["digest"]) == 64 for e in events)
    assert 0 < r["limit"] <= (360 if layer else 180)
    assert r["observer"] >= 0 and r["load"] >= 0
    for k, name in [("wall", "seconds"), ("cpu", "cpu")]:
        close(r[k], sum(a[name] for a in calls))
    if arm == "projected" and folder != "proto":
        assert r["policy_hash"] == sha(HERE / "solver.py")
    if arm == "two" and "policy_hash" in r:
        assert r["policy_hash"] == sha(HERE / "two.py")
    assert events[0]["role"] == "input" and events[0]["p"] == 0
    close(max(q["upper"] for q in events), r["peak"])
    if n >= 17:
        assert q["v"] == 0.5 and q["t"] == large.TC and all(e["estimated"] for e in events)
        assert events[0].get("digest", r["input"]) == q["hash"]
    if key.startswith("big") and n <= 15:
        for e in events:
            # Large jobs here have one finite mixture per channel.
            idx = js[0] // 2 if e["role"] == "input" else e["j"] // 2 + 1
            if e["role"] != "input":
                close(e["u"], exposure(q["p"])[0])
            close(e["radius"], q["states"][idx]["radius"])
    scores = signed(n, js, events)
    maps = []
    end = 1
    for k, c in enumerate(calls):
        j = js[k]
        u, det = exposure(q["p"])
        s = c["info"]
        assert c["j"] == j and c["det"] == det and c["start"] == end
        close(c["u"], u)
        pre = events[end - 1]
        if "digest" in pre:
            assert c["input"] == pre["digest"]
        if not k:
            assert c["input"] == q["hash"]
        if arm == "projected" and s["status"] == "complete":
            assert not s["orbit_allowed"] and s["backend"] == "midpoint"
        end = c["end"]
        part = events[c["start"] : end]
        assert all(z["j"] == j for z in part)
        if s["status"] == "complete":
            assert part and (part[-1]["role"] == "flip") == det
            close(part[-1]["p"], q["p"])
            close(part[-1]["u"], u)
        previous = 0.0
        for z in part:
            if z["role"] == "flip":
                assert det and z == part[-1]
                close(z["p"], 1.0 - probability(u))
            else:
                assert z["role"] == "mix" and previous < z["u"] <= u + 1.0e-12
                close(z["p"], probability(z["u"]))
                previous = z["u"]
        m = q["maps"][k]
        last = events[end - 1]
        vals = [a[0] for a in scores[c["start"] : end]]
        peak = max(vals) if vals and None not in vals else None
        maps.append(
            dict(
                path=path,
                key=key,
                arm=arm,
                n=n,
                V=q["v"],
                t=q["t"],
                j=j,
                p=q["p"],
                det=det,
                **{f"L{w}": m.get(f"L{w}") for w in (4, 6, 8)},
                **{
                    f"lower{w}": m.get(
                        f"lower{w}",
                        m.get(f"L{w}", 0.0) - m.get(f"e{w}", 0.0) if f"L{w}" in m else None,
                    )
                    for w in (4, 6, 8)
                },
                status=s["status"],
                peak=peak,
                raw=last["raw"] if part else None,
                defect=max((v.get("defect", 0) for v in part), default=None) if n <= 9 else None,
                prefixes=len(part),
                incoming=max(pre["bonds"]),
                out=max(last["bonds"]) if part else None,
                wall=c["seconds"],
                cpu=c["cpu"],
                rss=c["rss"],
                **stats(s),
            )
        )
    assert end == len(events)
    verified = all(x[0] is not None for x in scores)
    peak = max(x[0] for x in scores) if verified else None
    lower = max(x[1] for x in scores) if verified else None
    complete = len(calls) == len(js) and all(c["info"]["status"] == "complete" for c in calls)
    grade = r["status"]
    if (
        grade in ("unverified", "complete", "grade")
        and r["observer"] <= 600
        and r["wall"] <= r["limit"]
    ):
        if not verified:
            grade = "unverified"
        elif lower >= 0.01:
            grade = "miss"
        elif peak >= 0.01:
            grade = "inconclusive"
        elif complete:
            grade = "pass"
        else:
            grade = "partial"
    if grade == "pass":
        assert verified and complete and peak < 0.01 and r["worker_rss"] < 2048
        assert 0 < r["wall"] <= r["limit"] and r["observer"] <= 600
    failed = next(
        (z["j"] for z, (a, b) in zip(events, scores) if a is not None and a >= 0.01), None
    )
    rec = dict(
        path=path,
        key=key,
        group=folder,
        arm=arm,
        kind=q["kind"],
        n=n,
        V=q["v"],
        t=q["t"],
        input=q["hash"],
        status=grade,
        original=r["status"],
        first_miss_j=failed,
        stopped_j=calls[-1]["j"] if grade != "pass" else None,
        maps=len(calls),
        prefixes=len(events),
        peak=peak,
        raw=max(z["raw"] for z in events),
        lower=lower,
        allowed=r["limit"],
        wall=r["wall"],
        cpu=r["cpu"],
        rss=r["rss"],
        worker=r["worker_rss"],
        load=r["load"],
        observer=r["observer"],
        incoming=max(events[0]["bonds"]),
        out=max(events[-1]["bonds"]),
        bytes=max(z["storage"] for z in events),
        **{
            k: max((x[k] for x in maps if x[k] is not None), default=None)
            for k in (
                "work",
                "velocity",
                "compression",
                "residual",
                "cache",
                "temp",
                "update_cut",
                "defect",
                "lower4",
                "lower6",
                "lower8",
            )
        },
        **{
            k: sum(x[k] for x in maps)
            for k in (
                "mv",
                "forces",
                "iterations",
                "retries",
                "rank_retries",
                "action_s",
                "solve_s",
                "source_s",
                "retract_s",
                "setup_s",
                "pre",
                "check_s",
            )
        },
    )
    return (
        rec,
        maps,
        [key, ("proto" if folder == "proto" else arm), dict(opts=r["opts"], limit=r["limit"])],
    )


def compare(rows):
    rows = {r["path"]: r for r in rows}
    result = []
    for key, old in PAIRS.items():
        options = [
            r
            for r in rows.values()
            if r["group"] == "base" and r["key"] == key and r["status"] == "pass"
        ]
        assert min(options, key=lambda r: r["wall"])["arm"] == old
        for i in range(3):
            paths = [f"paired/{key}-{i}-{a}" for a in (old, "projected")]
            if not all(p in rows for p in paths):
                continue
            a, b = [rows[p] for p in paths]
            assert a["input"] == b["input"]
            if a["status"] != b["status"] or a["status"] != "pass":
                continue
            result.append(
                dict(
                    key=key,
                    prior=old,
                    pair=i,
                    first=old if i != 1 else "projected",
                    wall_old=a["wall"],
                    wall_new=b["wall"],
                    wall_ratio=a["wall"] / b["wall"],
                    cpu_ratio=a["cpu"] / b["cpu"],
                    rss_old=a["rss"],
                    rss_new=b["rss"],
                    rss_ratio=a["rss"] / b["rss"],
                    old_peak=a["peak"],
                    new_peak=b["peak"],
                )
            )
    return result


def export(write=False):
    if not __debug__:
        raise RuntimeError("enable Python assertions")
    sources()
    rows = []
    maps = []
    jobs = {}
    for path in sorted((HERE / "runs").glob("*/*.json.gz")):
        try:
            r, m, job = grade(path)
        except Exception:
            print("audit failed", path)
            raise
        rows.append(r)
        maps.extend(m)
        jobs[r["path"]] = job
    pairs = compare(rows)
    assert len(pairs) == 3 * len(PAIRS)
    bench = [r for r in rows if r["group"] in ("main", "blind") and r["arm"] == "projected"]
    keys = {r["key"] for r in bench if r["n"] <= 9}
    assert len(keys) == 77 and keys == set(json.loads(INDEX.read_text()))
    assert all(not jobs[r["path"]][2]["opts"] for r in bench)
    assert (
        len([r for r in bench if r["n"] <= 9 and r["group"] == "main" and r["kind"] == "layer"])
        == 48
    )
    assert len([r for r in bench if r["group"] == "blind"]) == 4
    for n in [11, 13, 15]:
        for k in [5, 6, 7]:
            assert f"main/bigl{n}v0.5k{k}-projected" in jobs
    for n in [11, 13, 15, 17, 25, 33]:
        assert f"main/bigs{n}v0.5k6-projected" in jobs
    shared = []
    for r in bench:
        old = [
            a
            for a in rows
            if a["key"] == r["key"] and a["arm"] != "projected" and a["group"] in ("base", "blind")
        ]
        if not old:
            continue
        assert all(a["input"] == r["input"] for a in old)
        best = min((a for a in old if a["status"] == "pass"), key=lambda a: a["wall"], default=None)
        shared.append(
            dict(
                key=r["key"],
                policies=" ".join(a["arm"] for a in old),
                best=best["arm"] if best else None,
                wall_old=best["wall"] if best else None,
                peak_old=best["peak"] if best else None,
                status=r["status"],
                wall=r["wall"],
                peak=r["peak"],
                ratio=best["wall"] / r["wall"] if best and r["status"] == "pass" else None,
            )
        )

    def save(name, val):
        p = HERE / name
        if write:
            p.write_text(val)
        else:
            assert val == p.read_text(), name

    def table(name, records):
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
        save(name, buf.getvalue())

    table("scores.csv", rows)
    table("maps.csv", maps)
    table("paired.csv", pairs)
    table("matched.csv", shared)
    save("jobs.json", json.dumps(jobs, indent=1) + "\n")
    print(
        len(rows),
        "attempts",
        len(maps),
        "maps",
        sum(r["prefixes"] for r in rows),
        "signed checkpoints",
        len(pairs),
        "passing pairs",
    )
    return rows, maps, pairs


if __name__ == "__main__":
    export("--write" in sys.argv)
