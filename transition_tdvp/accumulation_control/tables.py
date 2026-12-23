"""Rebuild every plotted number from committed observations and solver clocks."""

import csv, sys
from statistics import median
from .design import ARMS, OUT, JOBS, RETEST, SERIAL, raw, read, schedule, inputs, scored
from .ablate import variants
from ..multilayer_scaling.tables import losses, stats
from ..multilayer_scaling.grade import assess
from ..multilayer_scaling.worker import THREADS
from ..multilayer_scaling.variants import budget


def write(name, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def subset(r, names):
    return {k: r.get(k) for k in names.split()}


def check(x, j, m, opts):
    agenda = list(schedule(j))
    assert (
        x["threads"] == dict.fromkeys(THREADS, "1")
        and x["input"] == read(inputs(j).with_suffix(".json"))["hash"]
    )
    assert (
        x["M"] == len([r for r in agenda if r["op"] != "rotate"]) == j["M"]
        and x["method"] == m
        and x["opts"] == opts
    )
    if m == "depth":
        assert all(x["resolved"][k] == v for k, v in budget(j["M"]).items())
    assert x["stop"] != "interrupted"
    if x["stop"] == "complete":
        assert len(agenda) == len(x["calls"])
    prev = x["entered"]
    wall, cpu = x["setup"]["wall"], x["setup"]["cpu"]
    for i, c in enumerate(x["calls"], 1):
        assert all(c[k] == v for k, v in agenda[i - 1].items())
        assert c["event"] == i and c["input"] == prev
        wall += c["wall"]
        cpu += c["cpu"]
        assert wall == c["elapsed"] and cpu == c["cpu_sum"]
        if "output" not in c:
            assert x["stop"] != "complete" and i == len(x["calls"])
            continue
        prev = c["output"]
        assert c["rss"] < 2048 and wall <= j["limit"]
        s = c["info"]
        if c["op"] == "rotate":
            assert c["backend"] in ("Local.coherent", "paired")
        elif m in ("lift", "local"):
            assert s["width"] <= (5 if m == "lift" else 6) and s["retained"] <= 20
            assert (
                max(c["bonds"][s["left"] : s["left"] + s["width"] - 1]) <= 32
                and s["defect"] < 1.0e-8
            )
        else:
            assert s["backend"] == "midpoint" and not s["orbit_allowed"]
            assert len(s["exposures"]) == 2 and s["status"] == "complete"
    assert wall == x.get("elapsed", wall) and cpu == x.get("cpu_sum", cpu)


def details(c):
    s = c.get("info", {})
    d = stats(s)
    if "width" in s:
        d.update(
            subset(
                s,
                "defect trigger base_width prediction pred_marginal fit_defect fit_marginal post_marginal displacement movement gate_rank moment_bytes local_change",
            )
        )
        f = s["feedback"]
        d.update(
            memory_age=f.get("age"),
            memory_reason=f.get("reason"),
            memory_cosine=f.get("cosine"),
            trials=len(s.get("trials", [1])),
            contexts=sum(
                t.get("kind") == "context" and t.get("accepted", False) for t in s.get("trials", [])
            ),
        )
    if "pre_cuts" in s:
        d.update(subset(s, "allowance soft_warning chosen_cap seed"))
        d.update(subset(s.get("predictor", {}), "overlap beta beta_base"))
        d.update(
            subset(
                s.get("indicators", {}),
                "predicted_remaining predicted_solve projected_defect branch_overlap",
            )
        )
        d.update(
            correction=s["corrections"][-1],
            correction_count=len(s["corrections"]),
            matvecs=sum(t["matvecs"] for t in [s] + s["attempts"]),
        )
    return d


def rows(k, j, m, opts, sc, tag):
    x = read(raw(k, m))
    check(x, j, m, opts)
    assert sc["input"]["point"] == "pass"
    source = read(inputs(j).with_suffix(".json"))
    shared = dict(
        run=k,
        method=m,
        tag=tag,
        **subset(j, "kind case n t v depth M target"),
        input_bond=max(source.get("bonds", [64])),
        common_raw=sc["input"]["raw"],
    )
    outcome = "pass"
    result = []
    for i, r in enumerate(sc["rows"]):
        if m not in r:
            break
        c = x["calls"][i - 1] if i else x["setup"]
        a = r[m]
        assert all(a[f] == v for f, v in assess(a["raw"], a["radius"]).items())
        previous = outcome
        if previous == "pass" or a["point"] == "miss":
            outcome = a["point"]
        rr = dict(
            **shared,
            **subset(r, "event k layer index j op q effective change L4 e4 L6 e6"),
            **a,
            wall=c.get("elapsed", c["wall"]),
            cpu=c.get("cpu_sum", c["cpu"]),
            rss=c["rss"],
            bond=max(c.get("bonds", [shared["input_bond"]])),
            backend=c.get("backend", "setup"),
            prefix=outcome,
            first=int(previous == "pass" and outcome != "pass"),
            diagnostic=int(previous != "pass"),
            **details(c),
        )
        if i and r["j"] >= 0:
            for f in ("4", "6"):
                assert r["L" + f] >= -r["e" + f]
            if m in ("lift", "local"):
                assert a["actual"] == r["L" + str(a["width"])]
        result.append(rr)
    last = result[-1]
    nonpass = next((r for r in result if r["first"]), {})
    miss = next((r for r in result if r["point"] == "miss"), {})
    peak = max(result, key=lambda r: r["raw"])
    complete = x["stop"] == sc["stop"] == "complete"
    maps = [dict(r, kind="map") for r in result if r["j"] >= 0]

    def maxval(f):
        return max((r.get(f) or 0 for r in result), default=0)

    summary = dict(
        **shared,
        planned_q=j["q"],
        complete=int(complete),
        graded=last["event"],
        last_map=last["k"],
        last_pass=max([r["k"] for r in result if r["prefix"] == "pass"] or [-1]),
        status=outcome if complete or outcome != "pass" else "censored",
        first=nonpass.get("k"),
        first_event=nonpass.get("event"),
        miss=miss.get("k"),
        worst=peak["k"],
        worst_event=peak["event"],
        peak=peak["raw"],
        guarded=maxval("upper"),
        final=last["raw"],
        wall=last["wall"],
        cpu=last["cpu"],
        rss=maxval("rss"),
        output_rank=max([r["bond"] for r in result[1:]] or [0]),
        work=maxval("work"),
        width=maxval("width"),
        six=sum(r.get("width") == 6 for r in result),
        retained=maxval("retained"),
        unitarity=maxval("defect"),
        memory=maxval("moment_bytes"),
        discard=sum(r.get("discard", 0) for r in result),
        retries=sum(r["retries"] for r in result),
        iterations=sum(r["iters"] for r in result),
        **losses(maps),
    )
    lastcall = x["calls"][-1] if x["calls"] else {}
    status = dict(
        run=k,
        method=m,
        planned_maps=j["M"],
        accepted=sum("output" in c for c in x["calls"]),
        graded=last["event"],
        maps=last["k"],
        solver=x["stop"],
        observer=sc["stop"],
        charged_wall=lastcall.get("elapsed", last["wall"]),
        charged_cpu=lastcall.get("cpu_sum", last["cpu"]),
        rss=max(last["rss"], lastcall.get("rss", 0)),
        observer_s=sc["seconds"],
        failure_backend=None if complete else lastcall.get("backend"),
    )
    if complete:
        assert last["k"] == j["M"] and last["event"] == len(x["calls"])
    return result, summary, status


def timings():
    pairs = []
    for k in SERIAL:
        sc = read(scored(k))
        name = "timing-" + k
        for rep in range(1, 5):
            end = 0
            for pos, m in enumerate(ARMS if rep % 2 else reversed(ARMS), 1):
                x = read(raw(name, m, rep))
                assert x["position"] == pos and x["start_ns"] > end
                end = x["end_ns"]
                check(x, JOBS[k], m, {})
                base = read(raw(k, m))
                assert x["stop"] == "complete" and x["entered"] == base["entered"]
                assert [c["output"] for c in x["calls"]] == [c["output"] for c in base["calls"]]
                passed = True
                peak = 0
                for i, c in enumerate(x["calls"], 1):
                    a = sc["rows"][i][m]
                    passed &= a["point"] == "pass"
                    peak = max(peak, a["upper"])
                    pairs.append(
                        dict(
                            run=k,
                            rep=rep,
                            position=pos,
                            method=m,
                            k=c["k"],
                            passed=int(passed),
                            peak=peak,
                            wall=c["elapsed"],
                            cpu=c["cpu_sum"],
                            rss=c["rss"],
                        )
                    )
    write("timings.csv", pairs)
    matched = []
    for k in SERIAL:
        for left, right in (
            ("lift", "local"),
            ("siip", "projected"),
            ("depth", "projected"),
            ("local", "projected"),
        ):
            subset = [r for r in pairs if r["run"] == k and r["passed"]]
            end = min(
                max([r["k"] for r in subset if r["method"] == m] or [0]) for m in (left, right)
            )
            if not end:
                continue

            def times(m, field):
                return [r[field] for r in subset if r["method"] == m and r["k"] == end]

            for field in ("wall", "cpu"):
                a, b = times(left, field), times(right, field)
                assert len(a) == len(b) == 4
                ratios = [y / x for x, y in zip(a, b)]
                matched.append(
                    dict(
                        run=k,
                        first=left,
                        second=right,
                        k=end,
                        clock=field,
                        first_median=median(a),
                        second_median=median(b),
                        ratio=median(ratios),
                        low=min(ratios),
                        high=max(ratios),
                    )
                )
    write("matched.csv", matched)


def build(partial=False):
    events, summary, stops, probes = [], [], [], []
    tasks = [(k, k, "main", m, {}) for k in JOBS for m in ARMS] + list(variants())
    for label, key, tag, m, opts in tasks:
        if partial and not scored(label).exists():
            continue
        sc = read(scored(label))
        seq, s, t = rows(label, JOBS[key], m, opts, sc, tag)
        events.extend(seq)
        stops.append(t)
        if tag == "main":
            summary.append(s)
        else:
            probes.append(dict(s, parent=key))
    write("per_map.csv", events)
    write("completion.csv", stops)
    write("summary.csv", summary)
    write("ablation.csv", probes)
    print(
        len(events),
        "events",
        len(summary),
        "arms",
        len(probes),
        "ablations",
        sum(s["solver"] != "complete" for s in stops),
        "stops",
    )
    if not partial:
        write("regression.csv", [s for s in summary if s["run"] in RETEST])
        timings()


if __name__ == "__main__":
    build("--partial" in sys.argv)
