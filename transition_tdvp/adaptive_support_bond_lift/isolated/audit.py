"""Independent Test A isolated score reconstruction from attempted physical calls."""

import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path

from .campaign import HERE, LIMITS, arms, inventory, source, old, base

CALLS = HERE / "calls.jsonl.gz"


def near(x, y, tol=1e-9):
    assert abs(x - y) <= tol, (x, y, tol)


def grade(m, limit, margin):
    t, err = zip(*m["trace"])
    assert t[0] == 0.0 and all(a < b <= 0.125 for a, b in zip(t, t[1:]))
    assert all(e >= 0 and math.isfinite(e) for e in err)
    assert 0 < m["rss"] < 2048 and 0 < m["seconds"] < math.inf
    peak = max(err)
    if m["seconds"] > limit or m["status"] == "budget":
        label = "time"
    elif m["status"] != "complete":
        label = m["status"]
    else:
        assert t[-1] == 0.125
        label = "pass" if peak + margin < 0.01 else "loss" if peak - margin >= 0.01 else "uncertain"
    return label, peak + margin


def validate_gate(m, arm, row):
    n = row["row"][0]
    j = n // 2 - 1
    l, w, r, u = m["left"], m["width"], m["r"], m["off"]
    assert w in (4, 6) and w <= r <= min(8, n - 1)
    assert l == row["windows"][str(w)]["left"] and (m["j"], m["d"]) == (j, 2)
    assert m["split_rank"] <= (128 if arm in ("joint", "rank", "wide") else 32)
    assert m["retained"] == m["rank"] >= m["split_rank"] > 0
    assert len(m["trace"]) == 2 and m["post"] == m["trace"][-1][1]
    assert m["training"] >= 0 and 0 <= m["defect"] < 1.0e-8 and m["drift"] < 1.0e-8
    near(m["numerical"], m["pre"], row["inputs"]["input_error"] + 1.0e-8)
    near(m["numerical"], m["post"], m["displacement"] + 1.0e-7)
    assert m["pre"] + 1.0e-7 >= row["windows"][str(w)]["d"]
    bill = m["bill"]
    assert bill["depth"] == bill["gates"] == 1
    assert bill["max_unitary_defect"] < 1.0e-8
    queries = m["queries"]
    assert min(q["off"] for q in queries) == u
    assert max(q["off"] + q["r"] for q in queries) == u + r
    assert len(queries) == bill["fits"]
    for q in queries:
        assert (
            0 <= q["off"] <= q["left"] <= j < j + 2 <= q["left"] + q["w"] <= q["off"] + q["r"] <= n
        )
        assert q["left"] == row["windows"][str(q["w"])]["left"]
        assert q.get("defect", 0) < 1.0e-8
    assert not m["feedback"]["accepted"]
    if arm == "current":
        assert (w, r) == (4, min(n - 1, 6))
        return
    trials = m["trials"]
    fixed = {"rank": (4, 6), "wide": (6, 8), "44": (4, 4), "66": (6, 6), "68": (6, 8)}
    if arm in fixed:
        assert len(trials) == 1
        fw, fr = fixed[arm]
        assert (w, r) == (fw, min(n - 1, fr))
    assert (m["feedback"]["lo"], m["feedback"]["hi"]) == (u, u + r)
    assert m["feedback"]["reason"] == "cold" and m["feedback"]["age"] == 0
    if arm == "trigger":
        assert len(trials) == (2 if trials[0]["residual"] >= 0.01 else 1)
    assert 1 <= len(trials) == bill["proposals"] <= 4
    assert len({(a["w"], a["r"]) for a in trials}) == len(trials)
    (sel,) = [a for a in trials if a["selected"]]
    assert (l, w, m["chosen_r"]) == (sel["left"], sel["w"], sel["r"])
    near(sel["residual"], m["training"])
    assert len([a for a in trials if a["reason"] == "workspace"]) == bill["refused"]
    near(sum(a["seconds"] for a in trials if not a["selected"]), bill["rejected_s"])
    assert sum(a["seconds"] for a in trials) <= m["seconds"]
    assert bill["estimated_peak"] <= 1024**3
    seen = []
    for a in trials:
        assert a["left"] == row["windows"][str(a["w"])]["left"]
        assert a["w"] <= a["r"] <= min(n - 1, 8)
        if a["reason"] == "workspace":
            assert not a["selected"]
            continue
        top = [
            q
            for q in queries
            if (q["off"], q["r"], q["w"]) == (a["off"], a["r"], a["w"]) and "defect" in q
        ]
        assert len(top) == 1 and a["estimated_bytes"] <= 1024**3
        near(top[0]["residual"], a["residual"])
        seen.append((a["w"], a["r"]))
        near(max(a["physical"], a["reference"]), a["check"])
        assert a["defect"] < 1.0e-8
        assert u <= a["off"] and a["off"] + a["r"] <= u + r
        if a["selected"] and "prior_on_target" in a and arm != "trigger":
            assert a["own_on_target"] <= a["prior_on_target"] + 1e-7
    assert len(seen) == sum("defect" in q for q in queries)
    cuts = m["cuts"]
    assert len(cuts) == w - 1 and max(c["rank"] for c in cuts) == m["split_rank"]
    assert max(c["full"] for c in cuts) == bill["work_bond"]
    accrued = 0.0
    for k, c in enumerate(cuts):
        near(c["allowance"], math.sqrt(max(0, m["allowance"] ** 2 - accrued) / (len(cuts) - k)))
        accrued += c["discard"] ** 2
        assert 1 <= c["rank"] == min(c["cap"], c["natural"]) <= c["full"]
        tails = c["tails"]
        assert len(tails) == len(LIMITS) and all(x >= y >= 0 for x, y in zip(tails, tails[1:]))
        if c["rank"] < c["cap"]:
            assert c["discard"] <= 2.0e-5 / math.sqrt(len(cuts)) + 1.0e-9
        if c["rank"] == c["cap"]:
            near(c["discard"], tails[LIMITS.index(c["cap"])])
        if arm in ("joint", "rank"):
            assert c["cap"] == next((k for k, t in zip(LIMITS, tails) if t <= c["allowance"]), 128)
        else:
            assert c["cap"] == (128 if arm == "wide" else 32)
    near(sum(c["discard"] ** 2 for c in cuts), m["cut"])
    near(math.hypot(math.sqrt(m["cut"]), 1 - m["norm"]), m["displacement"])
    near(m["norm"] ** 2 + m["cut"], 1, 1e-8)


def assess(row, arm, m):
    n, v, t, p, kind = row["row"]
    margin = row["margin"]
    state, peak = grade(m, base.prev.budget(n), margin)
    x = row["inputs"]
    near(m["trace"][0][1], x["input_error"], 1e-8)
    first = next((u for u, e in m["trace"] if e + margin >= 0.01), None)
    geom = row["windows"]["4"]
    fields = dict(
        i=row["i"],
        n=n,
        v=v,
        t=t,
        p=p,
        kind=kind,
        seed=row["seed"],
        arm=arm,
        loss=geom["L"],
        opt=geom["d"],
        bin="low" if geom["L"] <= 1.0e-4 else "high" if geom["L"] >= 0.1 else "middle",
        peak=peak,
        first=first,
        status=state,
        reason=state,
        seconds=m["seconds"],
        rss=m["rss"],
        stored=m["retained"],
        margin=margin,
        motion=x["motion"],
        overlap=x["overlap"],
        bond=x["bond"],
        input_error=x["input_error"],
        checkpoints=len(m["trace"]),
        endpoint=m["trace"][-1][0],
        last=m["trace"][-1][1],
    )
    if arm == "ranked":
        fields["backend"] = m["backend"]
        fields["iterations"] = m.get("iterations")
        fields["matvecs"] = m.get("matvecs")
        fields["work"] = m.get("work_rank")
        fields["maximum"] = m.get("max_rank")
        assert m["backend"] in ("orbit", "midpoint", "input")
        if m["backend"] == "orbit":
            assert kind == "join"
        return fields
    if "post" not in m:
        assert m["status"] != "complete" and len(m["trace"]) == 1
        assert m["output"] == row["digest"] and m["retained"] == x["bond"]
        return fields
    validate_gate(m, arm, row)
    profile = row["profile"]
    l, w = m["left"], m["width"]
    exterior = max([1] + [r for k, r in enumerate(profile["before"], 1) if k <= l or k >= l + w])
    assert m["retained"] == max(exterior, m["split_rank"])
    selected = row["windows"][str(m["width"])]
    if state == "loss":
        fields["reason"] = (
            "support"
            if selected["d"] - margin >= 0.01
            else "split"
            if m["numerical"] + margin < 0.01
            else "fit"
        )
    bill = m["bill"]
    cap = 128 if arm in ("joint", "wide", "rank") else 32
    fields.update(
        pre=m["pre"],
        numerical=m["numerical"],
        post=m["post"],
        width=m["width"],
        chosen_r=m["chosen_r"],
        union=m["r"],
        split=m["split_rank"],
        inherited=exterior,
        work=bill["work_bond"],
        displacement=m["displacement"],
        training=m["training"],
        defect=m["defect"],
        check=m["check"],
        selected_opt=selected["d"],
        selected_loss=selected["L"],
        attempts=len(m.get("trials", [1])),
        rejected=bill.get("rejected_s", 0),
        queries=len(m["queries"]),
        refused=bill.get("refused", 0),
        cap=cap,
        maximum=bill["max_bond"],
        output_cap=m["retained"] <= cap,
        both_cap=max(x["bond"], m["retained"]) <= cap,
    )
    return fields


def check(row, i, item, identity, parent, baseline, prev):
    inp = tuple(row["row"])
    n = inp[0]
    profile = row["profile"]
    if "profile_initial" in row:
        prior = row["profile_initial"]
        assert prior["i"] == i and prior["rss"] < 2048
        if prior["digest"] == row["digest"]:
            assert prior["before"] == profile["before"] and prior["input"] == profile["input"]
    assert profile["i"] == i and profile["digest"] == row["digest"]
    assert len(profile["before"]) == len(profile["input"]) == n - 1
    assert max(profile["input"]) == row["inputs"]["bond"] and profile["rss"] < 2048
    assert row["i"] == i and (inp, row["seed"]) == item
    assert (
        row["source"] == baseline and row["parent"] == parent and row["adaptive_source"] == identity
    )
    assert row["digest"] == row["new_digest"] and len(row["digest"]) == 64
    assert max(row["rss"], row["new_rss"]) < 2048
    assert set(row["calls"]) == {"ranked", "current"} and set(row["methods"]) == set(arms(inp))
    if i < 758:
        digest, post = prev[item]
        assert row["digest"] == digest
        near(post, row["calls"]["current"]["post"], 1e-8)
    radius = row["inputs"]["radius"]
    margin = (
        4e-6 + (2 * radius + radius**2) * (math.sqrt(old.Q) + math.sqrt(1 - old.Q))
        if inp[-1] == "join"
        else 2e-6
    )
    near(row["margin"], margin, 1.0e-13)
    assert set(row["windows"]) == ({"2", "4", "6"} if n > 9 else {"4", "6"} if n > 5 else {"4"})
    for w, m in row["windows"].items():
        assert int(w) == m["w"] and m["left"] == n // 2 - int(w) // 2
        near(m["L"], m["ci"] - m["co"])
        assert m["d"] >= 0 and m["d"] ** 2 <= m["L"] + 1.0e-8
    assert set(row["spectra"]) == (set() if inp[-1] == "join" else {"input", "target"})
    for spec in row["spectra"].values():
        assert len(spec) == n - 1
        for cut in spec:
            assert len(cut["tails"]) == 5 and list(reversed(sorted(cut["tails"]))) == cut["tails"]
    return [assess(row, arm, m) for arm, m in {**row["calls"], **row["methods"]}.items()]


def load(path=CALLS):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def packed(x):
    return gzip.compress(x.encode(), mtime=0)


def audit(pack=None):
    from .analysis import summarize

    identity, parent = source(), base.prev.identity()
    baseline = old.sha((HERE / "baseline.py").read_bytes())
    prev = dict(base.archive())
    jobs = list(inventory())
    assert len(prev) == 758 and len(set(jobs)) == len(jobs) == 830
    rows = (
        [old.read(pack / "comparison" / f"{i}.json.gz") for i in range(len(jobs))]
        if pack
        else load()
    )
    assert len(rows) == len(jobs)
    scores = []
    for i, item in enumerate(jobs):
        try:
            if pack:
                rows[i]["profile"] = old.read(pack / "profiles" / f"{i}.json.gz")
                prior = pack / "initial" / f"{i}.json.gz"
                if prior.exists():
                    rows[i]["profile_initial"] = old.read(prior)
            scores.extend(check(rows[i], i, item, identity, parent, baseline, prev))
        except Exception as exc:
            raise ValueError(f"case {i}, {item}") from exc
    report = summarize(rows, scores)
    report["calls"] = len(scores)
    stream = io.StringIO()
    table = csv.DictWriter(stream, fieldnames=sorted(set().union(*(a.keys() for a in scores))))
    table.writeheader()
    table.writerows(scores)
    files = {
        "summary.json": (
            json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n"
        ).encode(),
        "scores.csv.gz": packed(stream.getvalue()),
    }
    if pack:
        files[CALLS.name] = packed(
            "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows)
        )
        for f, content in files.items():
            (HERE / f).write_bytes(content)
    else:
        assert (HERE / "summary.json").read_bytes() == files["summary.json"]
        assert gzip.decompress((HERE / "scores.csv.gz").read_bytes()).decode() == stream.getvalue()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path)
    result = audit(parser.parse_args().pack)
    print(result["calls"], result["criteria"])
