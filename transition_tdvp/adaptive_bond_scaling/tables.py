"""Rebuild the published tables without any scratch tensors."""

import csv
import gzip
import io
import sys
from collections import defaultdict
from functools import lru_cache
from statistics import median

from ..adaptive_drive.design import graded as old_grade
from ..multilayer_scaling.grade import assess
from ..noncommuting_drive.tables import footprint
from .design import (
    DATA,
    LIMITS,
    OPTIONS,
    design,
    grade,
    hash_obj,
    log,
    name,
    path,
    plan,
    read,
    ref,
    sha,
)


def table(file, rows, check):
    out = io.StringIO()
    w = csv.DictWriter(out, dict.fromkeys(k for row in rows for k in row), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    f = DATA / file
    b = out.getvalue().encode()
    if check:
        assert b == (gzip.decompress(f.read_bytes()) if file.endswith(".gz") else f.read_bytes()), (
            file
        )
    else:
        f.write_bytes(gzip.compress(b, mtime=0) if file.endswith(".gz") else b)
    print(file, len(rows))


@lru_cache(None)
def reference(case):
    return read(ref(case))


def losses():
    for f in sorted((DATA / "refs").glob("*.json.gz")):
        case = f.name.split(".")[0]
        a = reference(case)
        n, v, p, events = design(case, a["D"])
        assert a["schedule"] == hash_obj(events)
        assert len(a["rows"]) == len(events) or case.endswith("bulk")
        groups = defaultdict(list)
        for row, e in zip(a["rows"], events):
            assert all(row[k] == e[k] for k in ("event", "layer", "k", "j", "op"))
            assert row["omitted"] <= row["envelope"] + row["omit_radius"] + 1e-10
            if row["op"] == "bath":
                groups[row["layer"]].append(row)
        for l, rows in groups.items():
            for w in range(3, 7):
                x = [r["L" + str(w)] for r in rows]
                err = [r["e" + str(w)] for r in rows]
                b = [u - t for u, t in zip(x, err)]
                h = [u + t for u, t in zip(x, err)]
                yield dict(
                    case=case,
                    n=n,
                    v=v,
                    p=p,
                    layer=l,
                    width=w,
                    maps=len(rows),
                    max_loss=max(x),
                    max_lower=max(b),
                    max_upper=max(h),
                    small=sum(a <= 1e-4 for a in h),
                    large=sum(a >= 0.1 for a in b),
                    edge_large=sum(a >= 0.1 and r["j"] in (0, n - 3) for r, a in zip(rows, b)),
                    omitted=rows[-1]["omitted"],
                    omitted_lower=max(0.0, rows[-1]["omitted"] - rows[-1]["omit_radius"]),
                    omitted_upper=rows[-1]["omitted"] + rows[-1]["omit_radius"],
                )


def data(t, r, rep, case, D, key):
    if grade(t).exists():
        fresh = read(grade(t))
        assert fresh["run"] == sha(log(t))
        return fresh["states"]
    assert rep > 1
    states = read(grade(name(case, D, key)))["states"]
    if rep > 1 and len(states) < 2 + sum("output" in x for x in r["calls"]):
        # A repeat may outlast a pilot on a shared host. Only use a verified, identical path.
        assert case.startswith("11") and D == 5
        from ..adaptive_drive.design import raw

        q = f"{case[2:]}-{key}-1"
        old = read(old_grade(q))
        assert read(raw(q))["input"] == r["input"] and sha(raw(q)) == old["log"]
        states = [dict(old["common"], event=-1, digest=r["input"]), *old["states"]]
    return states


def trial(t, session):
    case, ds, key, rep = t.split("-")
    D, rep = int(ds), int(rep)
    n, v, p, events = design(case, D)
    r = read(log(t))
    samples = data(t, r, rep, case, D, key)
    refrows = reference(case)["rows"]
    assert r["plan"] == session["plan"] and r["schedule"] == hash_obj(events)
    src = session["inputs"][path(case).stem]
    assert r["source"] == src["sha"] and r["input"] == src["digest"]
    k0 = key.removesuffix("Scan")
    assert r["opts"] == OPTIONS[k0.removesuffix("hi")]
    assert r["kick"] == (0.0003 if k0.endswith("hi") else 0.001)
    method = r["opts"]["method"]
    label = dict(case=case, n=n, v=v, p=p, D=D, M=r["M"], policy=key, method=method)
    assert r["M"] == sum(e["op"] == "bath" for e in events)
    profile = next(k for k, x in LIMITS.items() if x == r["limit"])
    cpu = wall = 0.0
    pre = None
    post = False
    xs = []
    for i in range(-1, len(r["calls"]) + 1):
        a = r["calls"][i - 1] if i > 0 else None
        cost = a or (r["setup"] if i == 0 else dict(cpu=0.0, wall=0.0, rss=0.0))
        cpu += cost["cpu"]
        wall += cost["wall"]
        op = a["op"] if a else "input" if i < 0 else "conversion"
        h = a.get("output") if a else r["input" if i < 0 else "entered"]
        b = a.get("bonds") if a else r["initial" if i < 0 else "converted"]
        row = dict(
            **label,
            event=i,
            op=op,
            layer=a["layer"] if a else 0,
            k=a["k"] if a else 0,
            j=a["j"] if a else -1,
            status="stop" if not h else "ungraded",
            diagnostic=post,
            cpu=cost["cpu"],
            wall=cost["wall"],
            cumulative_cpu=cpu,
            cumulative_wall=wall,
            rss=cost["rss"],
            bond=max(b) if b else None,
        )
        if h and i + 1 < len(samples):
            x = samples[i + 1]
            assert h == x["digest"] and x["event"] == i
            assert assess(x["raw"], x["radius"]).items() <= x.items()
            row.update(status=x["point"], **{k: x[k] for k in ("raw", "lower", "upper", "radius")})
            row["center"] = "sigma" if i > len(refrows) else "principal"
        if a:
            assert pre == a["input"] and all(
                a[k] == val for k, val in events[i - 1].items() if k != "U"
            )
            z = a["info"]
            f = footprint(a)
            row.update(
                **f,
                backend=a["backend"],
                work=max(
                    [
                        z.get("work_rank", 0),
                        z.get("work", 0),
                        *([u.get("work", 0) for u in z.get("trials", [])]),
                    ]
                )
                or None,
            )
            if op == "kick" and h:
                if key != "cap32":
                    assert z["discard"] <= r["kick"] ** 2 * (1 + 1e-8)
                row["kick_cut"] = r["kick"] if key != "cap32" else 0.00003
            if method == "lift":
                row["displacement"] = z.get("displacement")
                if op == "bath":
                    w = z["width"]
                    assert z["left"] == min(max(0, a["j"] - (w - 3) // 2), n - w)
                    row.update(
                        width=w,
                        left=z["left"],
                        movement=z.get("movement"),
                        fit_defect=z.get("fit_defect"),
                    )
                    if key != "cap32":
                        assert z["discard"] <= r["opts"]["bath"] ** 2 * (1 + 1e-8)
            elif op == "bath":
                assert z["orbit_allowed"] is False
            if i <= len(refrows):
                u = refrows[i - 1]
                assert u["j"] == a["j"] and u["op"] == op and u["k"] == a["k"]
                row.update(
                    L4=u["L4"], L6=u["L6"], omitted=u["omitted"], omit_radius=u["omit_radius"]
                )
                if "width" in row:
                    row.update(actual=u[f"L{w}"], actual_radius=u[f"e{w}"])
        elif i == 0 and r["calls"] and "conversion" in r["calls"][0]["info"]:
            c = r["calls"][0]["info"]["conversion"]
            row.update(
                discard=sum(c["tails"]), displacement=c["displacement"], work=c["temporary_peak"]
            )
        if row["status"] != "pass":
            post = True
        xs.append(row)
        pre = h
    assert abs(cpu - r["cpu"]) < 1e-8 and abs(wall - r["wall"]) < 1e-8
    good = [x for x in xs if x["status"] == "pass" and not x["diagnostic"]]
    last = good[-1]
    fail = next((x for x in xs if x["status"] != "pass"), None)
    peak = max((x for x in xs if "upper" in x), key=lambda x: x["upper"])

    def top(k):
        return max((x[k] for x in xs if x.get(k) is not None and x["event"] > 0), default=None)

    ok = last["event"] == len(events) and r["stop"] == "complete"
    summary = dict(
        **label,
        rep=rep,
        profile=profile,
        limit=r["limit"],
        start_ns=r["start_ns"],
        stop=r["stop"],
        passed=ok,
        outputs=sum("output" in a for a in r["calls"]),
        prefix=last["event"],
        prefix_bath=last["k"],
        first_bad=fail["event"] if fail else None,
        reason=fail["status"] if fail else r["stop"],
        peak=peak["upper"],
        peak_event=peak["event"],
        initial=xs[0]["bond"],
        converted=xs[1]["bond"],
        stored=top("bond"),
        peak_stored=max(x["bond"] or 0 for x in xs),
        peak_measured_work=max(max(x.get("work") or 0, x["bond"] or 0) for x in xs),
        work=top("work"),
        width=top("width"),
        discarded=top("discard"),
        pre_tail=top("pre_tail"),
        max_retraction=top("compression"),
        rss=max(x["rss"] for x in xs),
        cpu=cpu,
        wall=wall,
        setup_cpu=r["setup"]["cpu"],
        bath_cpu=sum(x["cpu"] for x in xs if x["op"] == "bath"),
        kick_cpu=sum(x["cpu"] for x in xs if x["op"] == "kick"),
        prefix_cpu=last["cumulative_cpu"],
        prefix_wall=last["cumulative_wall"],
    )
    return summary, xs


def build(check=False, partial=False):
    session = read(DATA / "system.json")
    assert sha(DATA / "plan.json") == session["plan"] and read(DATA / "plan.json") == plan()
    trials = []
    allrows = []
    groups = defaultdict(list)
    trajectory = {}
    for f in sorted((DATA / "runs").glob("*.json.gz")):
        t = f.name.split(".")[0]
        if not grade(t[:-1] + "1").exists():
            if partial:
                continue
            raise AssertionError(t)
        s, xs = trial(t, session)
        key = (s["case"], s["D"], s["policy"])
        groups[key].append(s)
        trajectory[key + (s["rep"],)] = xs
        trials.append(s)
        allrows.extend(dict(x, rep=s["rep"]) for x in xs)
    grid = []
    paths = defaultdict(dict)
    for key, rs in groups.items():
        a = rs[0]
        assert a["rep"] == 1
        passed = [x for x in rs if x["passed"]]
        pool = passed or ([x for x in rs if x["stop"] == "complete"] or rs[:1])
        r = pool[0].copy()
        r.update(reps=len(rs), passes=len(passed), total_cpu=sum(x["cpu"] for x in rs))
        for k in ("cpu", "wall", "rss"):
            vals = [x[k] for x in pool]
            r[k] = median(vals)
            r[k + "_min"] = min(vals)
            r[k + "_max"] = max(vals)
        for k in ("setup_cpu", "bath_cpu", "kick_cpu", "prefix_cpu", "prefix_wall"):
            r[k] = median(x[k] for x in pool)
        grid.append(r)
        paths[key[:2]][key[-1]] = r
    pairs = []
    for (case, D), runs in paths.items():
        for selection in ("transfer", "cheapest", "historical"):
            a, b = runs.get("tail1500"), runs.get("published")
            if selection == "historical":
                if D != 5 or case not in ("11dweak", "11bweak"):
                    continue
                a, b = (
                    (runs["tail5000"], runs["lean"])
                    if case == "11bweak"
                    else (runs["tail3000"], runs["short"])
                )
            if selection == "cheapest":

                def cheapest(m, default):
                    valid = [
                        x
                        for x in runs.values()
                        if x["passed"]
                        and x["method"] == m
                        and x["policy"] != "cap32"
                        and not x["policy"].endswith("hi")
                    ]
                    return min(valid, key=lambda x: x["cpu"], default=default)

                a, b = cheapest("lift", a), cheapest("siip", b)
            if selection == "cheapest" and a and b is None and "lean" in runs:
                b = runs["lean"]
                selection = "extension"
            if not a or not b:
                continue
            same = min(a["prefix"], b["prefix"])
            both = a["passed"] and b["passed"]
            row = dict(
                case=case,
                n=a["n"],
                v=a["v"],
                p=a["p"],
                D=D,
                selection=selection,
                common_events=same,
                both=both,
            )
            common = set.intersection(
                *[{q["rep"] for q in groups[case, D, z["policy"]] if q["passed"]} for z in (a, b)]
            )
            row["common_pass_reps"] = "|".join(map(str, sorted(common)))
            for alg, x in [("lift", a), ("siip", b)]:
                key = (case, D, x["policy"])
                pool = [q for q in groups[key] if q["passed"]] or [x]
                if selection == "historical" and both and common:
                    pool = [q for q in pool if q["rep"] in common]
                    x = dict(x, **{k: median(q[k] for q in pool) for k in ("cpu", "wall", "rss")})
                for metric in ("cpu", "wall", "rss"):
                    row[alg + "_" + metric + "_min"] = min(q[metric] for q in pool)
                    row[alg + "_" + metric + "_max"] = max(q[metric] for q in pool)
                costs = [trajectory[key + (q["rep"],)][same + 1] for q in pool]
                row.update(
                    {
                        alg + "_" + k: x[k]
                        for k in (
                            "policy",
                            "passed",
                            "cpu",
                            "wall",
                            "rss",
                            "passes",
                            "stop",
                            "prefix",
                            "peak",
                        )
                    }
                )
                for k in ("cpu", "wall"):
                    row[alg + "_matched_" + k] = median(c["cumulative_" + k] for c in costs)
            if both:
                row.update(
                    cpu_ratio=row["siip_cpu"] / row["lift_cpu"],
                    wall_ratio=row["siip_wall"] / row["lift_wall"],
                )
            pairs.append(row)
    for f, data in [
        ("timing.csv", trials),
        ("events.csv.gz", allrows),
        ("summary.csv", grid),
        ("pairs.csv", pairs),
    ]:
        table(f, data, check)
    if not partial:
        table("layers.csv", list(losses()), check)


if __name__ == "__main__":
    build("--check" in sys.argv, "--partial" in sys.argv)
