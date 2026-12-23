"""Audit every accepted checkpoint directly. No archived verdicts needed."""

import argparse, csv, gzip, json
from collections import Counter
from pathlib import Path
import numpy as np
from .campaign import HERE, BASE, PAIRED, old, identity, arms, inventory, budget

ARCHIVE = HERE / "calls.jsonl.gz"
REPEATS = HERE / "repeats.jsonl.gz"
RETRIES = HERE / "retries.jsonl.gz"


def read(file=ARCHIVE):
    with gzip.open(file, "rt") as source:
        return [json.loads(s) for s in source]


def write(file, items):
    data = b"".join(
        json.dumps(x, separators=(",", ":"), allow_nan=False).encode() + b"\n" for x in items
    )
    file.write_bytes(gzip.compress(data, mtime=0))


def near(a, b, tol=1.0e-9):
    assert abs(a - b) <= tol, (a, b)


def grade(m, limit, margin):
    times = [u for u, e in m["trace"]]
    assert times[0] == 0 and all(u < v <= 0.125 for u, v in zip(times, times[1:]))
    assert all(np.isfinite(e) and e >= 0 for _, e in m["trace"])
    assert 0 < m["seconds"] and 0 < m["rss"] < 2048
    peak = max(e for _, e in m["trace"])
    done = m["seconds"] <= limit and times[-1] == 0.125 and m["status"] == "complete"
    if "complete" in m:
        assert done == m["complete"]
    if "peak" in m:
        near(peak, m["peak"])
    if not done:
        reason = "time" if m["seconds"] > limit or m["status"] == "budget" else m["status"]
    elif peak + margin < 0.01:
        reason = "pass"
    elif peak - margin >= 0.01:
        reason = "loss"
    else:
        reason = "uncertain"
    return reason, peak + margin


def binof(loss):
    return "low" if loss <= 1.0e-4 else "high" if loss >= 0.1 else "middle"


def gate(row, arm, m):
    n, v, t, p, kind = row["row"]
    w, r, l, off = m["width"], m["r"], m["left"], m["off"]
    j = n // 2 - 1
    limit = (6, 8) if arm == "6/8" else (4, 6)
    assert 2 <= w <= limit[0] and w <= r <= limit[1] and r < n
    assert l == row["windows"][str(w)]["left"]
    q = m["queries"]
    assert min(a["off"] for a in q) == off and max(a["off"] + a["r"] for a in q) == off + r
    for a in q:
        assert (
            0 <= a["off"] <= a["left"] <= j
            and j + 2 <= a["left"] + a["w"] <= a["off"] + a["r"] <= n
        )
        assert 2 <= a["w"] <= limit[0]
        if "defect" in a:
            assert a["defect"] < 1.0e-8
    if arm in ("4/6", "6/8", "combined"):
        assert (w, r) == (limit[0], min(n - 1, limit[1]))
    if arm == "single":
        assert (w, r) == (4, 4)
    if arm == "combined":
        assert not m["feedback"]["accepted"]
    assert m["bill"]["depth"] == m["bill"]["gates"] == 1 and m["bill"]["fits"] == len(q)
    assert m["cap"] == 32 and 0 < m["split_rank"] <= 32
    assert 0 <= m["defect"] < 1.0e-8 and 0 <= m["training"]
    assert len(m["trace"]) == 2 and m["post"] == m["trace"][-1][1]
    span = m["old_span"]
    assert (span["off"], span["r"]) == (off, r)
    for info in (span, m["selected_span"]):
        if info is None:
            continue
        near(info["active"] ** 2 + info["external"] ** 2, m["pre"] ** 2)
        assert 1 <= info["span"] <= 4**w and 0 <= info["outside"] <= 1 + 1.0e-8
    if arm in BASE:
        use = m["selected_span"] or span
        near(use["external"], use["missed"], 1.0e-7)
        near(use["training"], m["training"], 1.0e-7)
    assert row["windows"][str(w)]["d"] <= m["pre"] + 1.0e-7
    near(m["numerical"], m["pre"], row["inputs"]["input_error"] + 1.0e-8)
    near(m["numerical"], m["post"], m["displacement"] + 1.0e-7)


def assess(row, arm):
    n, v, t, p, kind = row["row"]
    m = row["calls"][arm]
    margin = row["margin"]
    loss = row["windows"]["4"]["L"]
    opt = row["windows"]["4"]["d"]
    status, peak = grade(m, budget(n), margin)
    a = row["inputs"]
    near(m["trace"][0][1], a["input_error"], 1.0e-8)
    prep = row["baseline"]["prep"] if arm == "ranked" and row["baseline"] else row["prep"]
    fields = dict(
        n=n,
        v=v,
        t=t,
        p=p,
        kind=kind,
        seed=row["seed"],
        arm=arm,
        loss=loss,
        bin=binof(loss),
        opt=opt,
        overlap=a["overlap"],
        motion=a["motion"],
        peak=peak,
        status=status,
        margin=margin,
        seconds=m["seconds"],
        total=prep + m["seconds"],
        rss=m["rss"],
        bond=a["bond"],
    )
    reason = status
    if "exception" in m:
        assert arm in ("single", "combined") and status == "SVD did not converge"
        assert m["recorder"] == old.sha((HERE / "record_stop.py").read_bytes())
        assert m["width"] == 4 and m["r"] in (4, 6) and len(m["trace"]) == 1
        assert m["output"] == row["digest"]
        fields.update(width=m["width"], r=m["r"])
    elif arm != "ranked":
        gate(row, arm, m)
        selected = row["windows"][str(m["width"])]
        span = m["old_span"]
        fields.update(
            pre=m["pre"],
            numerical=m["numerical"],
            post=m["post"],
            width=m["width"],
            r=m["r"],
            chosen_r=m["chosen_r"],
            rank=m["rank"],
            split=m["split_rank"],
            work=m["bill"]["work_bond"],
            defect=m["defect"],
            depth=m["bill"]["depth"],
            check=m["check"],
            training=m["training"],
            gap=max(a["gap"] for a in m["queries"]),
            leak=max(q.get("leak", 0.0) for q in m["queries"]),
            displacement=m["displacement"],
            selected_loss=selected["L"],
            selected_d=selected["d"],
            old_training=span["training"],
            outside=span["outside"],
            missed=span["missed"],
            active=span["active"],
            external=span["external"],
        )
        if status == "loss":
            if selected["d"] - margin >= 0.01:
                reason = "support"
            elif m["numerical"] + margin < 0.01:
                reason = "split"
            else:
                reason = "fit"
    else:
        fields.update(backend=m["backend"], rank=m.get("max_rank"), work=m.get("work_rank"))
    return dict(**fields, reason=reason)


def check(row, source, old_hash):
    n, v, t, p, kind = row["row"]
    assert row["j"] == n // 2 - 1 and row["source"] == source and len(row["digest"]) == 64
    assert 0 < row["rss"] < 2048 and row["prep"] > 0 and row["observer"] > 0
    if "observer_source" in row:
        assert (
            n == 14
            and v == 0
            and row["observer_source"] == old.sha((HERE / "smaller_observer.py").read_bytes())
        )
    if kind in ("join", "held"):
        assert row["baseline"] is None
    else:
        b = row["baseline"]
        assert b["digest"] == row["digest"] and b["identity"] == old_hash
        assert b["source"] == old.sha((HERE / "baseline.py").read_bytes())
        near(b["v2"], row["calls"]["V2"]["post"], 1.0e-7)
    a = row["inputs"]
    assert 0 <= a["input_error"] < 1.0e-7 and 0 <= a["motion"] <= 2
    assert -1.0e-8 <= a["overlap"] <= 1 + 1.0e-8
    margin = 2.0e-6
    if kind == "join":
        q = -0.5 * np.expm1(-0.25)
        margin = 4.0e-6 + (2 * a["radius"] + a["radius"] ** 2) * (np.sqrt(1 - q) + np.sqrt(q))
    near(row["margin"], margin, 1.0e-15)
    assert "4" in row["windows"]
    for k, o in row["windows"].items():
        assert o["w"] == int(k)
        near(o["L"], o["ci"] - o["co"])
        assert min(o["ci"], o["co"], o["L"]) >= -1.0e-8
        assert 0 <= o["d"] <= np.sqrt(max(o["L"], 0)) + 1.0e-6


def key(row):
    return tuple(row["row"])


def table(rows):
    index = {}
    for m in rows:
        k = tuple(m[f] for f in ("n", "v", "t", "p", "kind"))
        index.setdefault(k, {})[m["arm"]] = m
    return list(index.values())


def summarize(cases):
    def ok(r):
        return r["status"] == "pass"

    def passed(a):
        return sum(ok(x[a]) for x in cases if a in x)

    q = [x["combined"] for x in cases]
    return dict(
        n=len(q),
        passed={a: passed(a) for a in ("V2", "single", "combined", "ranked", "4/6", "6/8")},
        optimal4=sum(m["opt"] + m["margin"] < 0.01 for m in q),
        gains=sum(ok(x["combined"]) and not ok(x["V2"]) for x in cases),
        regressions=sum(ok(x["V2"]) and not ok(x["combined"]) for x in cases),
        strict_output={a: sum(ok(x[a]) and x[a]["rank"] <= 32 for x in cases) for a in PAIRED},
        strict_both={
            a: sum(ok(x[a]) and x[a]["rank"] <= 32 and x[a]["bond"] <= 32 for x in cases)
            for a in PAIRED
        },
        median_ratio=float(np.median([x["combined"]["peak"] / x["V2"]["peak"] for x in cases]))
        if cases
        else None,
        failures={
            a: dict(Counter(x[a]["reason"] for x in cases if not ok(x[a])))
            for a in ["V2", "combined", "ranked"]
        },
    )


def held_ok(m):
    return (
        m["kind"] == "held" and m["motion"] >= 0.02 and m["overlap"] > 1.0e-4 and m["bin"] == "low"
    )


def conclusions(rows):
    groups = table(rows)

    def subset(fn):
        return [g for g in groups if fn(g["combined"])]

    held = subset(held_ok)
    result = {
        k: summarize(subset(lambda m: m["kind"] == k))
        for k in ("main", "high", "field", "transient", "join", "held")
    }
    for category in ("low", "middle", "high"):
        result[f"main_{category}"] = summarize(
            subset(lambda m: m["kind"] == "main" and m["bin"] == category)
        )
    result["transfer"] = summarize(held)
    result["late"] = summarize(
        [x for x in held if x["combined"]["v"] * x["combined"]["t"] >= 1.0 - 1.0e-14]
    )
    times = {
        n: float(
            np.median(
                [
                    x["combined"]["seconds"]
                    for x in groups
                    if x["combined"]["kind"] == "main" and x["combined"]["n"] == n
                ]
            )
        )
        for n in (5, 7, 9)
    }
    result["medians"] = times
    h = result["transfer"]
    b = result["main"]
    lo = result["main_low"]
    result["criteria"] = dict(
        no_resource_stops=all(
            m["status"] in ("pass", "loss", "uncertain")
            for m in rows
            if m["kind"] in ("held", "main") and m["arm"] == "combined"
        ),
        time=max(times.values()) < 1,
        low_gain=lo["gains"] - lo["regressions"] >= 10,
        regressions=b["gains"] >= b["regressions"] and b["regressions"] <= 0.05 * b["n"],
        transfer=h["n"] >= 6
        and h["gains"] - h["regressions"] >= 3
        and result["late"]["gains"] >= 1
        and h["median_ratio"] < 0.75,
    )
    return result


def verify(data, paired, retries):
    inventory_list = list(inventory())
    assert len(data) == len(inventory_list) == 722
    assert [(key(r), r["seed"]) for r in data] == inventory_list
    h = old.verify()
    f = identity()
    scores = []
    expected = []
    originals = {}
    for row in data:
        check(row, f, h)
        assert row["rep"] is None and set(row["calls"]) == set(arms(key(row)))
        originals[key(row)] = row
        for arm in row["calls"]:
            result = assess(row, arm)
            scores.append(result)
            if arm == "ranked" and result["kind"] == "main" and result["status"] == "time":
                expected.append(key(row))
    assert len(retries) == len(expected)
    assert set(map(key, retries)) == set(expected)
    stat = Counter()
    for r in retries:
        original = originals[key(r)]
        assert r["identity"] == h and r["source"] == old.sha((HERE / "retry.py").read_bytes())
        assert r["digest"] == original["digest"] and r["rss"] < 2048
        near(r["call"]["trace"][0][1], original["inputs"]["input_error"])
        stat[grade(r["call"], 16, 2.0e-6)[0]] += 1
    expected = {
        (i, a, case)
        for case, seed in inventory_list
        if seed is not None
        for a in PAIRED
        for i in (0, 1)
    }
    got = set()
    pairs = {}
    delta = 0.0
    for row in paired:
        check(row, f, h)
        assert len(row["calls"]) == 1
        arm = next(iter(row["calls"]))
        case = key(row)
        o = originals[case]
        got.add((row["rep"], arm, case))
        assert row["digest"] == o["digest"] and row["seed"] == o["seed"]
        a, b = [assess(r, arm) for r in (row, o)]
        assert a["status"] == b["status"]
        delta = max(delta, abs(a["peak"] - b["peak"]))
        pairs.setdefault((case, row["rep"]), {})[arm] = a
    assert got == expected and len(paired) == len(expected) and delta <= 1.0e-7
    result = conclusions(scores)
    result["retry"] = dict(stat)
    result["repeat_max_delta"] = delta
    result["repeat_n"] = len(paired)
    both = [g for g in pairs.values() if all(g[a]["status"] == "pass" for a in PAIRED)]
    result["matched_pairs"] = len(both)
    result["matched_times"] = (
        {a: float(np.median([g[a]["seconds"] for g in both])) for a in PAIRED} if both else {}
    )
    result["paired_ratio"] = (
        float(np.median([g["combined"]["seconds"] / g["V2"]["seconds"] for g in both]))
        if both
        else None
    )
    result["max_mib"] = max(
        [r["rss"] for r in data + paired + retries]
        + [r["baseline"]["rss"] for r in data if r["baseline"]]
    )
    return scores, result


def report(scores, result, write_out=False):
    import io

    def output(name, data):
        file = HERE / name
        if write_out:
            file.write_bytes(data)
        elif file.suffix == ".gz":
            assert gzip.decompress(file.read_bytes()) == gzip.decompress(data), file
        else:
            assert file.read_bytes() == data, file

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=sorted(set().union(*(m.keys() for m in scores))))
    writer.writeheader()
    writer.writerows(scores)
    output("scores.csv.gz", gzip.compress(buf.getvalue().encode(), mtime=0))
    output("summary.json", (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())


def audit(out=None):
    if out:
        data = [old.read(out / "data" / (old.label(*case) + ".json.gz")) for case, _ in inventory()]
        paired = [old.read(p) for p in sorted(out.glob("repeat-*/*.json.gz"))]
        retries = [old.read(p) for p in sorted((out / "retries").glob("*.json.gz"))]
    else:
        data, paired, retries = map(read, (ARCHIVE, REPEATS, RETRIES))
    scores, r = verify(data, paired, retries)
    if out:
        for file, rows in zip((ARCHIVE, REPEATS, RETRIES), (data, paired, retries)):
            write(file, rows)
    report(scores, r, bool(out))
    print("Isolated Test A", len(data), len(scores), r["main"]["passed"], r["criteria"])
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path)
    audit(p.parse_args().pack)
