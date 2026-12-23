"""Join independent grades to closed traces. Durations here never include scoring."""

import csv, io, gzip, sys
from collections import defaultdict
from statistics import median
from .run import DATA, PLAN, HERE, read, sha, trace, score, schedule, hash_obj
from ..multilayer_scaling.grade import assess
from .engine import groups

BASE = HERE.parent / "adaptive_bond_scaling" / "data"


def write(file, rows, check=False):
    s = io.StringIO()
    w = csv.DictWriter(
        s, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
    )
    w.writeheader()
    w.writerows(rows)
    raw = s.getvalue().encode()
    target = DATA / file
    if file.endswith(".gz"):
        raw = gzip.compress(raw, 6, mtime=0)
    if check:
        a = target.read_bytes()
        assert a == raw or file.endswith(".gz") and gzip.decompress(a) == gzip.decompress(raw), file
    else:
        target.write_bytes(raw)


def read_tab(file):
    with (DATA / file).open() as f:
        return list(csv.DictReader(f))


def source(plan, partial):
    for t in plan["jobs"]:
        if score(t).exists():
            c, d, m, k, r = t.split("-")
            yield "block", c, int(d), m, k, int(r), trace(t), score(t)
        elif not partial:
            raise FileNotFoundError(t)
    for folder in ("stream", "old", "strongold"):
        for f in sorted((DATA / folder).glob("*.scores.json.gz")):
            name = f.name.split(".")[0]
            c, k, *r = name.split("-")
            d = 75 if c.endswith("uniform") or folder == "strongold" else 5
            yield (
                folder,
                c,
                d,
                ("lift" if k == "tail1500" else "siip"),
                k,
                int(r[0]) if r else 1,
                f.with_name(name + ".json.gz"),
                f,
            )
    for f in sorted((BASE / "scores").glob("*.json.gz")):
        c, d, k, r = f.name.split(".")[0].split("-")
        if k not in ("published", "short", "tail1500") or f"{c}-{d}" not in tasks(plan):
            continue
        yield (
            "archive",
            c,
            int(d),
            "lift" if k == "tail1500" else "siip",
            k,
            int(r),
            BASE / "runs" / f.name,
            f,
        )


def tasks(plan):
    return set(plan["specs"]) | {f"{a['case']}-5" for a in plan["stream"]["tasks"].values()}


def details(x):
    kids = [x] + x.get("attempts", []) + ([x["substep"]] if "substep" in x else [])
    its = [a for q in kids for a in q.get("it", [])]
    fits = [f for a in its for f in a.get("fits", [])]
    sel = [x] + ([x["substep"]] if "substep" in x else [])
    return dict(
        peak_attempt_chi=max((a.get("chi") or 0 for a in kids), default=0),
        peak_attempt_bytes=max((a.get("stored") or 0 for a in kids), default=0),
        selected_rounding=sum(a.get("rounding", 0.0) for a in sel),
        iterations=len(its),
        fits=len(fits),
        retry=int(len(kids) > 1),
        refined=int("substep" in x),
        depth=sum(a.get("depth", 0) for a in sel),
        width=max(a.get("width", 0) for a in sel),
        peak_active=max([a["active"] for a in its] or [0]),
        unitarity=max([f["unitarity"] for f in fits] or [0]),
        fit_rank=max([f["rank"] for f in fits] or [0]),
        carry=int(x.get("reason") == "carry"),
        **{
            k: x.get(k)
            for k in (
                "work",
                "discard",
                "compression",
                "defect",
                "local",
                "rounding",
                "normal",
                "herm",
                "overlap",
                "stored",
                "feedback_bytes",
            )
        },
    )


def evaluate(job, refs, plan):
    src, c, d, m, k, r, log, g = job
    raw = read(log)
    grades = read(g)
    assert grades["run"] == sha(log), g
    states = grades["states"]
    e = schedule(c, d)
    assert raw["schedule"] == hash_obj(e)
    assert raw["stop"] != "complete" or raw["calls"]
    n, v, p, baths = refs[c, d]
    info = dict(
        source=src,
        case=c,
        n=n,
        v=v,
        p=p,
        D=d,
        baths=baths,
        events=len(e),
        method=m,
        policy=k,
        rep=r,
    )
    block = src == "block"
    endpoint = block and raw["mode"] == "end"
    boundaries = {q[-1][0]: i for i, q in enumerate(groups(e, "prefix"), 1)}
    if block:
        assert raw["plan"] == sha(PLAN)
        calls = {q["event"]: q for q in raw["calls"]}
        want = [0] + (list(boundaries) if endpoint else list(range(1, len(e) + 1)))
        assert list(calls) == want[: len(calls)]
    else:
        calls = {0: raw["setup"], **{q["event"]: q for q in raw["calls"]}}
    assert all(abs(sum(u[t] for u in calls.values()) - raw[t]) < 1e-6 for t in ("cpu", "wall"))
    assert [q["event"] for q in states[:2]] == [-1, 0]
    assert [q["event"] for q in states[1:]] == [
        i for i, y in calls.items() if not i or "output" in y
    ][: len(states) - 1]
    ref = read(DATA / "refs" / (c + ".json.gz"))["rows"]
    starts = {k: g[0][0] for g in groups(e, "prefix") for k, _ in g}
    windows = None
    if block and len(boundaries) < len(e) and raw["mode"] != "raw":
        windows = read(DATA / "observe" / (c + ".json.gz"))["rows"]
    rows = []
    for a in states:
        i = a["event"]
        x = calls.get(i, {})
        event = e[i - 1] if i > 0 else dict(op="input" if i < 0 else "conversion", k=0, layer=0)
        for field, val in assess(a["raw"], a["radius"]).items():
            assert a[field] == val, (g, i)
        chart = details(x) if block else dict(width=x.get("info", {}).get("width") or 0)
        b = ref[i - 1] if i > 0 else {}

        def prefix_loss(o):
            if windows is None:
                return o["L"]
            label = str(o["left"]) + "," + str(o["width"])
            return sum(windows[j]["loss"][label] for j in range(starts[i], i + 1))

        chi = (
            x.get("chi")
            if block
            else max(x["bonds"] if i > 0 else raw["initial" if i < 0 else "converted"])
        )
        omission = b.get("omitted")
        rows.append(
            dict(
                **info,
                event=i,
                k=event["k"],
                layer=event["layer"],
                op=event["op"],
                group=boundaries.get(i),
                cpu=x.get("cpu"),
                wall=x.get("wall"),
                rss=x.get("rss"),
                chi=chi,
                omitted=omission,
                L4=b.get("L4"),
                L6=b.get("L6"),
                ratio=a["raw"] / omission
                if omission and omission > b.get("omit_radius", 1e-6) * 10
                else None,
                **{
                    h: a.get(h)
                    for h in (
                        "point",
                        "raw",
                        "upper",
                        "lower",
                        "radius",
                        "z_signal",
                        "z_error",
                        "z_omitted_error",
                        "true_defect",
                        "est_error",
                        "weak_error",
                        "weak_est_error",
                        "weak_defect",
                        "min_y",
                    )
                },
                actual_cumulative=max(
                    (prefix_loss(o) for o in a.get("actual", [])), default=a.get("L_support")
                ),
                actual=max((o["L"] for o in a.get("actual", [])), default=a.get("L_support")),
                **chart,
            )
        )
    bad = next((a for a in rows if a["point"] != "pass"), None)
    miss = next((a for a in rows if a["point"] == "miss"), None)
    peak = max(rows, key=lambda a: a["upper"])
    last = rows[-1]
    stop = raw["stop"]
    delivered = sum("output" in y for i, y in calls.items() if i)
    status = "pass" if not bad else bad["point"]
    if delivered != len(rows) - 2:
        status = "ungraded"
    elif stop != "complete":
        status = stop
    elif endpoint:
        status = "endpoint " + status
    else:
        assert last["event"] == len(e) and len(rows) == len(e) + 2

    def top(field):
        return max(
            [
                abs(a[field]) if field == "normal" else a[field]
                for a in rows
                if a.get(field) is not None
            ]
            or [None]
        )

    def sums(field):
        return sum(a.get(field, 0) or 0 for a in rows)

    summary = dict(
        **info,
        status=status,
        stop=stop,
        pass_full=status == "pass",
        outputs=delivered,
        graded=len(rows) - 2,
        last=last["event"],
        first=bad["event"] if bad else None,
        miss=miss["event"] if miss else None,
        prefix=None if endpoint else max(0, bad["event"] - 1 if bad else last["event"]),
        peak=peak["upper"],
        peak_event=peak["event"],
        last_upper=last["upper"],
        last_ratio=last["ratio"],
        omitted=last["omitted"],
        z_error=last["z_error"],
        z_signal=last["z_signal"],
        z_omitted_error=last["z_omitted_error"],
        cpu=raw["cpu"],
        wall=raw["wall"],
        rss=max(u["rss"] for u in calls.values()),
        chi=top("chi"),
        width=top("width"),
        whole=sum(a["width"] == int(n) for a in rows),
        support_loss=top("actual"),
        cumulative_support_loss=top("actual_cumulative"),
        peak_attempt_chi=top("peak_attempt_chi"),
        peak_attempt_bytes=top("peak_attempt_bytes"),
        selected_rounding=top("selected_rounding"),
        **{
            f: top(f)
            for f in (
                "depth",
                "fit_rank",
                "work",
                "unitarity",
                "peak_active",
                "defect",
                "rounding",
                "herm",
                "est_error",
                "weak_error",
                "weak_est_error",
                "normal",
                "stored",
                "feedback_bytes",
            )
        },
        **{
            f: sums(f) if block else None
            for f in ("iterations", "fits", "retry", "refined", "carry")
        },
        bath_compression=max(
            (a["compression"] for a in rows if a["op"] == "bath" and block), default=None
        ),
        kick_compression=max(
            (a["compression"] for a in rows if a["op"] == "kick" and block), default=None
        ),
    )
    return summary, rows


def build(check=False, partial=False):
    plan = read(PLAN)
    assert plan["engine"] == sha(HERE / "engine.py") and plan["stream"] == read(
        DATA / "streaming_plan.json"
    )
    refs = {
        (a["case"], int(a["D"])): tuple(a[k] for k in ("n", "v", "p", "baths"))
        for a in read_tab("cmi.csv")
    }
    allrows = []
    summary = []
    pairs = defaultdict(list)
    for job in source(plan, partial):
        a, rows = evaluate(job, refs, plan)
        allrows.extend(rows)
        summary.append(a)
        pairs[job[:5]].append(a)
    pooled = []
    for key, s in pairs.items():
        a = s[0]
        d = {k: a[k] for k in ("source", "case", "D", "method", "policy")}
        d.update(
            trials=len(s),
            passed=sum(x["pass_full"] for x in s),
            worst_peak=max(x["peak"] for x in s),
        )
        for k in ("cpu", "wall", "rss"):
            v = [x[k] for x in s]
            d.update({k + "_min": min(v), k: median(v), k + "_max": max(v)})
        pooled.append(d)
    for f, x in [("events.csv.gz", allrows), ("results.csv", summary), ("timings.csv", pooled)]:
        write(f, x, check)
        print(f, len(x))


if __name__ == "__main__":
    build("check" in sys.argv, "partial" in sys.argv)
