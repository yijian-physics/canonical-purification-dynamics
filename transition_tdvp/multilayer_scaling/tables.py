"""Rebuild public tables from timestamped worker logs and independent grades."""

import csv, sys
from statistics import median
from .config import JOBS, OUT, METHODS, DEPTH, events, rawlog, read
from .grade import assess, path
from .variants import VARIANTS
from .extra import EXTRA
from .worker import THREADS, solver, POLICY, digest, load, driver
from dataclasses import asdict
from ..adaptive_local_lift.solver import start


def table(name, rows):
    cols = dict.fromkeys(c for r in rows for c in r)
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def check(log, j, inp, key, m, r):
    assert log["threads"] == dict.fromkeys(THREADS, "1")
    assert (log["input"], log["key"], log["method"], log["rep"]) == (inp["hash"], key, m, r)
    assert (
        log["stop"] in {"complete", "budget", "hard-wall", "memory", "nonfinite"}
        or log["stop"] == log["calls"][-1]["info"]["status"]
    )
    options = j.get(m, {})
    assert log["options"] == (
        {**read(POLICY)["new"], **options} if m == "lift" else asdict(solver.Policy(**options))
    )
    state, mem = log["entered"], None
    elapsed, cpu = log["setup"]["wall"], log["setup"]["cpu"]
    agenda = list(events(j))
    if log["stop"] == "complete":
        assert len(log["calls"]) == len(agenda)
    for i, (c, event) in enumerate(zip(log["calls"], agenda), 1):
        assert c["input"] == state and mem == c["mem_in"]
        assert c["event"] == i and all(c[k] == x for k, x in event.items())
        mem = c["mem_out"]
        elapsed += c["wall"]
        cpu += c["cpu"]
        assert c["elapsed"] == elapsed and c["cpu_sum"] == cpu
        if "output" not in c:
            assert i == len(log["calls"]) and log["stop"] != "complete"
            continue
        assert elapsed <= j["limit"] and c["rss"] < 2048
        s = c["info"]
        if c["j"] < 0:
            assert j["drive"] and c["backend"] == ("Local.coherent" if m == "lift" else "paired")
            if m == "lift":
                assert [g["left"] for g in s["gates"]] == list(range(0, j["n"], 2))
        elif m == "lift":
            assert (
                c["backend"] == "Local"
                and 3 <= s["width"] <= 5
                and s["left"] == start(j["n"], c["j"], 3, s["width"])
            )
            assert max(c["bonds"][s["left"] : s["left"] + s["width"] - 1]) <= 32
            assert s["retained"] <= options.get("m", 20)
        else:
            assert (
                c["backend"] == "midpoint"
                and not s["orbit_allowed"]
                and s["exposures"] == [0.0, driver.exposure(j["q"])[0]]
            )
            assert all(a["backend"] == "midpoint" for a in s["attempts"])
        state = c["output"]
    assert log.get("elapsed", elapsed) == elapsed and log.get("cpu_sum", cpu) == cpu


def stats(s, atol=False):
    if "width" in s:
        return dict(
            work=s["work"],
            discard=s["lost"],
            retained=s["retained"],
            omitted=s["omitted"],
            feedback=s["feedback"]["accepted"],
            retries=0,
            iters=0,
        )
    if "pre_cuts" not in s:
        return dict(discard=0, retries=0, iters=0)
    alltries = s["attempts"] + [s]
    details = [x for a in alltries for x in a["details"]]
    return dict(
        work=max(a["work_rank"] for a in alltries),
        discard=sum(sum(z["tails"]) for z in s["pre_cuts"]),
        pre_rank=s["pre_cuts"][-1]["pre_rank"],
        shift=s["pre_cuts"][-1]["shift"],
        compression=s["compression"],
        update_cut=max((x.get("update_cut", 0) for x in details), default=0),
        local=s["local_checks"][-1],
        relative=s["max_res"],
        rtol_first=(
            min(0.99, 1.0e-7 / max(details[0]["source_norm"], 1.0e-30))
            if atol
            else details[0]["rtol"]
        )
        if details
        else None,
        atol=1.0e-7 if atol else None,
        absolute=max((x["source_norm"] * x["rel"] for x in details), default=0),
        solves=len(details),
        iters=sum(a["iterations"] for a in alltries),
        retries=len(s["attempts"]) + sum(a["retries"] for a in alltries),
        prepasses=len(s["pre_cuts"]),
    )


def describe(peak, low, high):
    if high <= 1.0e-4:
        return "small"
    if low >= 0.1:
        return "large"
    return "middle" if low > 1.0e-4 and high < 0.1 else "uncertain"


def losses(rows):
    out = {}
    maps = [r for r in rows if r["kind"] == "map"]
    for label in ("4", "6", "actual"):
        name = "L" + label if label != "actual" else label
        if not maps or any(name not in r for r in maps):
            continue
        xs = [r[name] for r in maps]
        es = [r["e" + label] for r in maps]
        hi = max(x + e for x, e in zip(xs, es))
        lo = max(x - e for x, e in zip(xs, es))
        out.update(
            {
                "peak" + label: max(xs),
                "upper" + label: hi,
                "sum" + label: sum(xs),
                "sumRad" + label: sum(es),
                "band" + label: describe(max(xs), lo, hi),
                "smallThrough" + label: next(
                    (r["k"] - 1 for r, x, e in zip(maps, xs, es) if x + e > 1.0e-4), maps[-1]["k"]
                ),
            }
        )
    return out


def rows_for(key, j, m, logs, sc, inp):
    common = dict(
        run=key,
        method=m,
        protocol=j["channel"],
        case=j["case"],
        N=j["n"],
        V=j["v"],
        t=j["t"],
        q=j["q"],
        target=j["target"],
        D=j["depth"],
        reps=len(logs),
        source=j["source"],
        input_bond=max(inp["bonds"]),
    )
    results = []
    grade = "pass"
    for i, r in enumerate(sc["rows"]):
        if m not in r:
            break
        obs = r[m]
        assert assess(obs["raw"], obs["radius"]) == obs
        prior = grade
        if obs["point"] == "miss" or grade == "pass":
            grade = obs["point"]
        calls = [a["calls"][i - 1] for a in logs] if i else [a["setup"] for a in logs]
        info = calls[0].get("info", {})
        costs = [a["elapsed" if i else "wall"] for a in calls]
        cpus = [a["cpu_sum" if i else "cpu"] for a in calls]
        row = dict(
            **common,
            **{k: v for k, v in r.items() if k not in METHODS and not k.endswith("_conversion")},
            **obs,
            prefix=grade,
            first=int(prior == "pass" and grade != "pass"),
            diagnostic=int(prior != "pass"),
            bond=max(calls[0].get("bonds", inp["bonds"])),
            backend=calls[0].get("backend", "setup"),
            wall=median(costs),
            wall_min=min(costs),
            wall_max=max(costs),
            cpu=median(cpus),
            rss=max(a["rss"] for a in calls),
            **stats(info, j.get("absolute", False)),
        )
        if r["j"] >= 0:
            for w in (4, 6):
                row[f"left{w}"] = start(j["n"], r["j"], 3, w)
        results.append(row)
    return results


def summarize(rows, depth):
    a = rows[-1]
    worst = max(rows, key=lambda r: r["raw"])
    miss = next((r for r in rows if r["point"] == "miss"), {})
    first = next((r for r in rows if r["first"]), {})
    done = a["k"] == depth * (a["N"] // 2) and a["kind"] == "map"
    return dict(
        **{
            k: a[k]
            for k in (
                "run",
                "method",
                "protocol",
                "case",
                "N",
                "V",
                "t",
                "q",
                "target",
                "D",
                "reps",
                "source",
                "input_bond",
            )
        },
        depth=depth,
        complete=int(done),
        last_map=a["k"],
        status=a["prefix"] if done or a["prefix"] != "pass" else "censored",
        first_nonpass=first.get("k"),
        first_miss=miss.get("k"),
        first_event=first.get("event"),
        first_kind=first.get("kind"),
        right_censored=int(not miss),
        peak=worst["raw"],
        max_upper=max(x["upper"] for x in rows),
        worst=worst["k"],
        worst_event=worst["event"],
        final=a["raw"],
        guarded=a["upper"],
        output_bond=max((x["bond"] for x in rows[1:]), default=0),
        work=max(x.get("work", 0) for x in rows),
        iterations=sum(x["iters"] for x in rows),
        retries=sum(x["retries"] for x in rows),
        wall=a["wall"],
        wall_min=a["wall_min"],
        wall_max=a["wall_max"],
        cpu=a["cpu"],
        rss=max(x["rss"] for x in rows),
        effective=a.get("effective"),
        **losses(rows),
    )


def build(partial=False):
    out, summary, stops, timing = [], [], [], []
    jobs = {**JOBS, **VARIANTS, **EXTRA}
    for key, j in jobs.items():
        if partial and not path(key).exists():
            continue
        sc = read(path(key))
        inp = read(OUT / "inputs" / (j["source"] + ".json"))
        assert digest(load(OUT / "inputs" / (j["source"] + ".npz"))) == inp["hash"]
        assert sc["input"]["point"] == "pass"
        histories = {}
        for m in j.get("arms", METHODS):
            logs = [read(rawlog(key, m, r)) for r in range(1, j["reps"] + 1)]
            histories[m] = logs
            for r, log in enumerate(logs, 1):
                check(log, j, inp, key, m, r)
                assert [c.get("output") for c in log["calls"]] == [
                    c.get("output") for c in logs[0]["calls"]
                ]
            rows = rows_for(key, j, m, logs, sc, inp)
            out.extend(rows)
            log = logs[0]
            end = log["calls"][-1] if log["calls"] else {}
            stops.append(
                dict(
                    run=key,
                    method=m,
                    requested=j["depth"] * (j["n"] // 2),
                    accepted=sum("output" in c and c["j"] >= 0 for c in log["calls"]),
                    graded=rows[-1]["k"],
                    last_event=rows[-1]["event"],
                    solver=log["stop"],
                    observer=sc["stop"],
                    incurred_wall=end.get("elapsed", log["setup"]["wall"]),
                    incurred_cpu=end.get("cpu_sum", log["setup"]["cpu"]),
                    observer_s=sc["seconds"],
                    conversion=sc["rows"][0][m + "_conversion"],
                    peak_rss=max([log["setup"]["rss"]] + [c["rss"] for c in log["calls"]]),
                    failed_event=None if "output" in end else end.get("event"),
                    failed_backend=None if "output" in end else end.get("backend"),
                )
            )
            for depth in DEPTH:
                if depth <= j["depth"]:
                    cut = [a for a in rows if a["layer"] <= depth]
                    summary.append(summarize(cut, depth))
        if len(histories) == 2:
            last = None
            for r, pair in enumerate(zip(*histories.values()), 1):
                a, b = sorted(pair, key=lambda x: x["position"])
                assert a["position"] == 1 and b["position"] == 2 and a["end_ns"] <= b["start_ns"]
                if r > 1:
                    assert a["method"] != last
                last = a["method"]
                for row in sc["rows"]:
                    if any(m not in row or row[m]["point"] != "pass" for m in METHODS):
                        break
                    if row["kind"] != "map":
                        continue
                    x, y = [d["calls"][row["event"] - 1] for d in pair]
                    timing.append(
                        dict(
                            run=key,
                            rep=r,
                            lead=last,
                            k=row["k"],
                            layer=row["layer"],
                            index=row["index"],
                            lift=x["elapsed"],
                            siip=y["elapsed"],
                            lift_cpu=x["cpu_sum"],
                            siip_cpu=y["cpu_sum"],
                            wall_ratio=y["elapsed"] / x["elapsed"],
                            cpu_ratio=y["cpu_sum"] / x["cpu_sum"],
                        )
                    )
    table("per_map.csv", out)
    table("summary.csv", summary)
    table("completion.csv", stops)
    table("matched.csv", timing)
    print(
        len(out),
        "grades",
        len(summary),
        "prefixes",
        len(stops),
        "arms",
        len(timing),
        "matched timings",
    )


if __name__ == "__main__":
    build("--partial" in sys.argv)
