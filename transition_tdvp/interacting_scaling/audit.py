"""Read-only regrading by default. No solver evolution in this audit."""

from pathlib import Path
import sys, csv, io, json, gzip
import numpy as np
from .harness import HERE, sha, GUARD, direct, CLOCKS, m
from .ranked import audit as ra
from ..adaptive_support_bond_lift.audit import check_manifest
from .cert.run import BASE


def load(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def close(a, b):
    assert abs(a - b) < 1.0e-11, (a, b)


def expected(n, v, study, T, h):
    screen = study == "screen"
    if screen:
        for i, op in enumerate(direct.initialize(n, True)):
            yield 0.0, 0.0, False, i, False, i == n - 1, op
    times = [a for a in (CLOCKS if study == "B" else direct.TIMES) if a < T] + [T]
    for t, dt, anchor in direct.grid(times, h):
        for bath in [False, True] if anchor and study == "B" else [False]:
            ops = m.lift.reconstruct(n, t) if bath else direct.schedule(n, v, dt, screen)
            for i, op in enumerate(ops):
                last = i + 1 == len(ops)
                yield t, dt, bath, i, anchor and last, last, op


def summary(name, r, s, n, v, arm, study):
    mixes = [q for q in s if q["mix"]]
    failed = next((i + 1 for i, q in enumerate(s) if q.get("guard", 0) >= 0.01), 0)
    f = s[failed - 1] if failed else {}

    def top(k):
        return max(x.get(k, 0) for x in s)

    return dict(
        name=name,
        study=study,
        n=n,
        V=v,
        arm=arm,
        status=r["status"],
        last=s[-1]["t"],
        passed_to=r.get("done")
        if not failed
        else max(
            (
                q["t"]
                for q in s[: failed - 1]
                if q["last"] and (study != "B" or q["bath"] or q["t"] not in CLOCKS)
            ),
            default=0.0,
        ),
        first=failed or None,
        miss_layer=f.get("t"),
        miss_op=f.get("op"),
        miss_bath=f.get("bath"),
        first_best=f.get("best"),
        first_fitted=f.get("one"),
        peak=r.get("peak"),
        common=max((q["guard"] for q in s if q["clock"] and "guard" in q), default=None),
        split_peak=max(
            (
                q["post"] + q["radius"] + GUARD if "post" in q else q["split"]
                for q in s
                if "split" in q or "post" in q
            ),
            default=None,
        ),
        optima=sum("best" in q for q in mixes),
        best=max((q["best"] for q in mixes if "best" in q), default=None),
        one=max((q["one"] for q in s if "one" in q), default=None),
        one_l2=np.sqrt(sum(q["one"] ** 2 for q in s)) if all("one" in q for q in s) else None,
        split_error=top("splitting") if "post" in s[0] else None,
        wall=r["wall"],
        cpu=r["cpu"],
        observer=r["observer"],
        rss=r["rss"],
        factors=len(s),
        mix=len(mixes),
        warm=sum(q["warm"] for q in mixes),
        moments=sum(q["moments"] for q in mixes),
        over4=sum(q["cols"] > 4 for q in mixes),
        full_fit=sum(q["full"] for q in mixes),
        support=top("width"),
        query=top("query"),
        with_gauge=top("span"),
        depth=top("depth"),
        cols=top("cols"),
        retained=top("retained"),
        bond=top("stored"),
        work=top("work"),
        cache=top("cache"),
        storage=top("state_bytes"),
        scratch=top("scratch"),
        accept=sum(q["feedback"] for q in s),
        age=top("age"),
        canon_s=sum(x["canonical"] for x in s),
        fit_s=sum(x["fit"] for x in s),
        defect=top("defect"),
        max_cut=top("cut"),
        sum_cut=sum(x["cut"] for x in s),
    )


def grade(path):
    r = load(path)
    a = r["spec"]
    n, v, arm, study, s = a["n"], a["v"], a["arm"], a["study"], r["seq"]
    T = a["T"] or (1.2 if study == "B" else 2.0)
    policy = {"pro": HERE / "pilot.py", "new": HERE / "policy.py"}.get(
        arm, HERE.parent / "causal_sweep_lift" / "solver.py"
    )
    assert sha(policy) == r["solver"]
    assert 0 < r["rss"] < 2048 and 0 < r["wall"] and a["limit"] <= 180
    assert not a["theta"] or (a["theta"] == 0.37 and n == 7 and v == 0.83)
    prev = peak = 0.0
    schedule = expected(n, v, study, T, a["h"])
    count = 0
    for q, (t, h, b, i, c, last, op) in zip(s, schedule):
        count += 1
        assert (
            q["t"],
            q["h"],
            q["bath"],
            q["i"],
            q["clock"],
            q["last"],
            q["j"],
            q["d"],
            q["op"],
        ) == (t, h, b, i, c, last, op.j, op.width, op.kind)
        close(q["p"], op.arg)
        assert (
            0 <= q["left"] <= op.j < op.j + op.width <= q["left"] + q["width"] <= n
            and q["width"] <= q["query"] < n
        )
        assert q["defect"] < 1e-8 and 0 <= q["cut"] < 1 and prev < q["elapsed"] <= r["wall"]
        prev = q["elapsed"]
        if arm == "new":
            assert q["age"] <= 5 and q["width"] <= 5
        if n <= 9 and a["observe"]:
            assert "post" in q
            if last and not b:
                assert "continuous" in q
        if "post" in q:
            x = max(q["post"] + q["radius"], q.get("continuous", 0) + q.get("delta", 0)) + GUARD
            close(q["guard"], x)
            peak = max(peak, x)
            if x >= 0.01 and not (b and a["continue_b"]):
                assert count == len(s)
    assert count == len(s) > 0
    close(peak, r["peak"] or 0.0)
    status = r["status"]
    assert status in (
        "complete",
        "miss",
        "rejected",
        "bound",
        "observer",
        "time",
        "unverified",
        "memory",
    )
    if status in ("complete", "unverified"):
        assert (
            next(schedule, None) is None
            and r["done"] == T
            and r["wall"] <= a["limit"]
            and r["observer"] <= 420
        )
        assert peak < 0.01 and (status == "complete") == all("guard" in q for q in s)
    if status == "miss":
        assert peak >= 0.01
    if status == "rejected":
        assert r["why"]
    if status == "time":
        assert r["wall"] >= a["limit"]
    row = summary(path.name[:-8], r, s, n, v, arm, study)
    if status == "unverified":
        row["passed_to"] = None
    if not all("guard" in q for q in s):
        row["passed_to"] = max(
            [
                q["t"]
                for q in s
                if q["last"] and q.get("guard", 1) < 0.01 and (study != "B" or q["bath"])
            ],
            default=None,
        )
    return row, a


def verify17():
    p = HERE / "cert"
    r = load(p / "main.json.gz")
    s = r["seq"]
    assert r["options"] == json.loads((HERE / "policies.json").read_text())["new"]
    assert r["prior"] == BASE >= float(np.loadtxt(HERE / "ranked/density48.txt")[-1, -1])
    phase = json.loads((p / "phase.json").read_text())
    assert phase["gauge"] < 1e-11 and phase["offset"] < 1.0e-8 and phase["minimum"] > 0
    r["observer"] += phase["wall"]
    assert r["wall"] < 180 and r["observer"] < 420 and max(r["rss"], phase["rss"]) < 2048
    schedule = list(expected(17, 0.5, "screen", 2.0, 0.025))
    assert len(s) == len(schedule) == 7889 and r["status"] == "complete"
    e = np.loadtxt(HERE / "ranked/density48.txt")
    vals = []
    prev = 0.0
    nc = 0
    for q, (t, h, b, i, clock, last, op) in zip(s, schedule):
        assert (q["t"], q["i"], q["op"], q["j"], q["d"], q["clock"]) == (
            t,
            i,
            op.kind,
            op.j,
            op.width,
            clock,
        )
        close(q["p"], op.arg)
        assert (
            q["width"] <= 5
            and q["query"] <= 5
            and q["retained"] <= 20
            and q["stored"] <= 32
            and q["age"] <= 5
            and q["defect"] < 1e-8
        )
        if t == 0:
            assert GUARD <= q["split"] < 1.0e-5
        elif q["mix"] or i == 61:
            nc += 1
            z = q["cert"]
            assert 0 <= z["gap"] < 1 and z["cost"] >= 0 and sum(z["w"]) == 17
            assert len(z["dist"]) == len(z["upper"]) == len(q["err"]) == 1 + int(i >= 61)
            for a, err, upper in zip(z["dist"], q["err"], z["upper"]):
                assert min(err, a, z["scale"], z["lip"]) >= 0
                close(
                    (a * z["scale"] + z["lip"] * (err + 2.0e-9)) / (1 - z["gap"])
                    + z["cost"]
                    + GUARD,
                    upper,
                )
            close(q["split"], z["upper"][0])
            if i >= 61:
                close(q["err"][1], e[np.where(e[:, 1] == t)[0][0], 3])
                close(q["continuous"], z["upper"][1])
        else:
            close(q["split"], prev + q["cut"] + q["defect"] + 1.0e-11)
        prev = q["split"]
        q["guard"] = max(prev, q.get("continuous", 0.0))
        vals.append(q["guard"])
    assert nc == 4182 == phase["count"] and max(vals) < 0.01
    close(max(vals), r["peak"])
    r["done"] = 2.0
    return summary("cert17", r, s, 17, 0.5, "new", "screen")


def save(file, value, write):
    p = HERE / file
    if write:
        p.write_text(value)
    else:
        assert p.read_text() == value, file


def audit(write=False):
    if not __debug__:
        raise RuntimeError("use assertions")
    for f in ("plan", "screen", "frozen"):
        for line in (HERE / (f + ".sha256")).read_text().splitlines():
            code, path = line.split()
            assert sha(path) == code, path
    check_manifest(HERE.parent / "causal_sweep_lift/distribution.sha256")
    rows = []
    jobs = {}
    for p in sorted((HERE / "lift").glob("*.json.gz")):
        r, a = grade(p)
        jobs[r["name"]] = a
        rows.append(r)
    rows.append(verify17())
    data = {r["name"]: r for r in rows}
    assert all(
        data[k]["status"] == "complete" and data[k]["last"] == 2
        for k in ("cert17", "mid7v0.5", "mid7v1.4", "mid9", "mid914", "blind")
    )
    assert all(
        jobs[k]["options"] == json.loads((HERE / "policies.json").read_text())["new"]
        for k in ("mid7v0.5", "mid7v1.4", "mid9", "mid914", "blind")
    )
    for base in ("mid7v0.5", "mid7v1.4", "noc7"):
        a = data[base]
        b = data["detail" + base]
        assert b["status"] == "complete" and b["optima"] > 1500
        close(a["peak"], b["peak"])
    assert data["base9"]["first"] == 642 and data["noc7"]["peak"] > data["mid7v1.4"]["peak"]
    ratios = []
    cpus = []
    for i in range(3):
        q = data[f"pair{i}"]
        z = ra.grade(HERE / "ranked/timing" / f"pair{i}.json.gz")
        assert q["status"] == z["status"] == "complete"
        assert (q["n"], q["V"], q["study"]) == (z["n"], z["V"], z["study"]) == (7, 0.5, "screen")
        ratios.append(z["wall"] / q["wall"])
        cpus.append(z["cpu"] / q["cpu"])
    comp = load(HERE / "compare-new.json.gz")
    assert comp["status"] == "unverified" and len(comp["seq"]) == 2887
    close(max(r["diff"] for r in comp["seq"]), comp["peak"])
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    save("lift.csv", buf.getvalue(), write)
    save("jobs.json", json.dumps(jobs, indent=2) + "\n", write)
    extra = [
        ra.grade(ra.HERE / ".." / "long" / f.name)
        for f in sorted((HERE / "long").glob("*.json.gz"))
    ]
    assert [x["n"] for x in extra] == [25, 33, 65]
    if extra:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(extra[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(extra)
        save("long.csv", buf.getvalue(), write)
    result = dict(
        graded=len(rows),
        records=sum(x["factors"] for x in rows),
        passes=sum(x["status"] == "complete" for x in rows),
        paired_ranked_over_lift=ratios,
        paired_cpu=cpus,
        peak17=data["cert17"]["peak"],
        common17=data["cert17"]["common"],
        intermethod17=comp["peak"],
    )
    print(result)
    save("summary.json", json.dumps(result, indent=2) + "\n", write)
    return data


if __name__ == "__main__":
    audit("--write" in sys.argv)
