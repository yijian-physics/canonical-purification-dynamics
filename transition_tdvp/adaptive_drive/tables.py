"""Join grades to the original, hash-checked path and repeated solver timings."""

import csv
import io
from statistics import median
import sys

from ..multilayer_scaling.grade import assess
from ..noncommuting_drive.reference import path
from ..noncommuting_drive.tables import footprint
from .design import CASES, DATA, KICK, POLICIES, config, graded, raw, tag, parent, read, plan
from .launch import code
from .repeat import passed


def table(name, rows, check=False):
    f = DATA / (name + ".csv")
    out = io.StringIO()
    writer = csv.DictWriter(out, dict.fromkeys(k for r in rows for k in r), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = out.getvalue().encode()
    if check:
        assert f.read_bytes() == data, f
    else:
        f.write_bytes(data)
    print(name, len(rows))


def costs(c, k, rep, res):
    p = POLICIES[k]
    assert res["opts"] == p and res["code"] == code(p["method"]) and res["kick"] == KICK
    cfg = config(c)
    assert cfg["digest"] == res["input"] and cfg["schedule_sha256"] == res["schedule_sha256"]
    assert res["stop"] != "interrupted" and len(res["calls"]) <= 29
    row = dict(case=c, method=p["method"], policy=k, rep=rep, stop=res["stop"])
    for name in ("cpu", "wall"):
        times = [x[name] for x in res["calls"]]
        setup = res["setup"][name]
        total = res["cpu_sum" if name == "cpu" else "elapsed"]
        assert abs(total - setup - sum(times)) < 1e-9
        row[name] = total
        row[name + "_setup"] = setup
        for op in ("bath", "kick"):
            row[name + "_" + op] = sum(x[name] for x in res["calls"] if x["op"] == op)
    row["rss_mib"] = max(x["rss"] for x in [res["setup"], *res["calls"]])
    return row


def records(c, k, ref, require_reps=True):
    t = tag(c, k)
    doc = read(graded(t))
    runs = [read(raw(t))]
    if passed(c, k):
        for r in (2, 3):
            if require_reps or raw(tag(c, k, r)).exists():
                runs.append(read(raw(tag(c, k, r))))
    first = runs[0]
    assert parent.sha(raw(t)) == doc["log"]
    samples = doc["states"]
    info = dict(case=c, method=POLICIES[k]["method"], policy=k)
    timing = [costs(c, k, i, r) for i, r in enumerate(runs, 1)]
    for r in runs:
        assert len(r["calls"]) == len(first["calls"])
        assert r["entered"] == samples[0]["digest"] and r["stop"] == first["stop"]
        assert len(samples) == 1 + sum("output" in x for x in r["calls"])
        for i, x in enumerate(r["calls"], 1):
            assert x["input"] == samples[i - 1]["digest"]
            assert {
                q: v for q, v in config(c)["events"][i - 1].items() if q != "U"
            }.items() <= x.items()
            if "output" in x:
                assert x["output"] == samples[i]["digest"]
            else:
                assert i == len(r["calls"]) and r["stop"] != "complete"

    events = []
    prior = None
    for i in range(-1, len(first["calls"]) + 1):
        a = first["calls"][i - 1] if i > 0 else None
        g = doc["common"] if i == -1 else samples[i] if i < len(samples) else None
        r = dict(
            **info,
            event=i,
            **(
                {x: a[x] for x in ("k", "layer", "j", "op")}
                if a
                else dict(k=0, layer=0, j=-1, op="conversion" if i == 0 else "input")
            ),
        )
        if g is not None:
            assert assess(g["raw"], 2e-7).items() <= g.items()
            if i >= 0:
                assert g["event"] == i
            b = a["bonds"] if a else first["initial" if i < 0 else "converted"]
            r.update(
                raw=g["raw"],
                lower=g["lower"],
                upper=g["upper"],
                status=g["point"],
                bond=max(b),
                bonds="|".join(map(str, b)),
                norm=g.get("norm"),
            )
        else:
            r.update(status=first["stop"], raw=None, bond=None)
        time = a or (first["setup"] if i == 0 else dict(wall=0.0, cpu=0.0, rss=0.0))
        r.update(wall=time["wall"], cpu=time["cpu"], rss_mib=time["rss"])
        if i == 0 and info["method"] == "lift":
            init = first["calls"][0]["info"]["conversion"]
            r.update(
                discard=sum(init["tails"]), tolerance=init["eps"], displacement=init["displacement"]
            )
        if a:
            meta = a["info"]
            r.update(**footprint(a), before_bond=prior, backend=a["backend"])
            if g and a["op"] == "kick":
                z = g["audit"]
                assert z["pre"] == events[-1]["raw"] and z["discard"] == r["discard"]
                r.update(
                    tolerance=KICK,
                    displacement=z["shift"],
                    exact_conjugation=z["exact"],
                    error_delta=g["raw"] - z["pre"],
                )
            if a["op"] == "bath":
                x = ref[i - 1]
                r.update(L4=x["L4"], L6=x["L6"])
                if info["method"] == "lift":
                    w = meta["width"]
                    r.update(
                        tolerance=POLICIES[k]["bath"],
                        width=w,
                        left=meta["left"],
                        actual=x[f"L{w}"],
                        actual_radius=x[f"e{w}"],
                        displacement=meta["displacement"],
                    )
        if r.get("tolerance") is not None:
            assert r["discard"] <= r["tolerance"] ** 2 * (1 + 1e-9)
        prior = r["bond"]
        events.append(r)

    accepted = [x for x in events if x["raw"] is not None]
    peak = max(accepted, key=lambda x: x["upper"])
    first_bad = next((x for x in events if x["status"] != "pass"), None)
    last = accepted[-1]
    prefix = events[events.index(first_bad) - 1] if first_bad else last
    stop = first["stop"]
    assert (stop == "complete") == (last["event"] == 29)
    summary = dict(
        **info,
        stop=stop,
        passed=passed(c, k),
        reps=len(runs),
        completed=last["event"],
        prefix=prefix["event"],
        prefix_baths=prefix["k"],
        first_miss=next((x["event"] for x in accepted if x["status"] == "miss"), None),
        first_bad=first_bad and first_bad["event"],
        first_status=first_bad and first_bad["status"],
        peak_event=peak["event"],
        raw_peak=peak["raw"],
        guarded_peak=peak["upper"],
        final_raw=last["raw"] if stop == "complete" else None,
        final_guarded=last["upper"] if stop == "complete" else None,
        initial_bond=events[0]["bond"],
        converted_bond=events[1]["bond"],
        peak_bond=max((r["bond"] for r in accepted[2:]), default=None),
        peak_bath_bond=max((r["bond"] for r in accepted if r["op"] == "bath"), default=None),
        final_bond=last["bond"],
        max_discard=max(
            (r["discard"] for r in accepted if r.get("discard") is not None), default=None
        ),
        bath_tolerance=POLICIES[k].get("bath"),
        kick_tolerance=KICK,
        max_kick_shift=max(
            (r["displacement"] for r in accepted if r["op"] == "kick"), default=None
        ),
        max_actual_upper=max(
            (r["actual"] + r["actual_radius"] for r in accepted if "actual" in r), default=None
        ),
        rss_mib=max(r["rss_mib"] for r in timing),
    )
    for q in ("wall", "cpu"):
        values = [x[q] for x in timing]
        summary.update({q: median(values), q + "_min": min(values), q + "_max": max(values)})
    return summary, events, timing


def best(rows):
    for c in CASES:
        selected = {}
        for m in ("lift", "siip"):
            candidates = [x for x in rows if x["case"] == c and x["method"] == m and x["passed"]]
            if candidates:
                selected[m] = min(candidates, key=lambda x: x["cpu"])
        r = dict(case=c)
        for m in ("lift", "siip"):
            x = selected.get(m, {})
            for key in ("policy", "cpu", "wall", "rss_mib", "guarded_peak", "peak_bond"):
                r[m + "_" + key] = x.get(key)
        for q in ("cpu", "wall"):
            r[q + "_ratio"] = r["siip_" + q] / r["lift_" + q] if len(selected) == 2 else None
        yield r


def build(check=False):
    assert parent.hash_obj(plan()) == parent.hash_obj(read(DATA / "plan.json"))
    scores, events, times = [], [], []
    for c in CASES:
        ref = read(path(c))["rows"]
        for k in POLICIES:
            s, e, t = records(c, k, ref)
            scores.append(s)
            events.extend(e)
            times.extend(t)
    for name, rows in [
        ("summary", scores),
        ("events", events),
        ("timings", times),
        ("best", list(best(scores))),
    ]:
        table(name, rows, check)


if __name__ == "__main__":
    build("--check" in sys.argv)
