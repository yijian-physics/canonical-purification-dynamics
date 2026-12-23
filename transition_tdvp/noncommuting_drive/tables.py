"""Rebuild every measurement table from immutable solver and observer records."""

import csv
import io
import sys

from ..adaptive_local_lift.solver import start
from ..multilayer_scaling.config import read
from ..multilayer_scaling.grade import assess
from . import archive
from .fresh import select
from .grade import scored
from .launch import check
from .protocol import DATA, ORDER, METHODS, N, CASES, log, sha
from .reference import path


def table(name, rows, verify):
    text = io.StringIO(newline="")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(text, fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    f = DATA / (name + ".csv")
    body = text.getvalue().encode()
    if verify:
        assert f.read_bytes() == body, name
    else:
        f.write_bytes(body)
    print(name, len(rows))


def band(lo, hi):
    if hi <= 1e-4:
        return "small"
    if lo >= 0.1:
        return "large"
    return "middle" if lo > 1e-4 and hi < 0.1 else "uncertain"


def footprint(r):
    info = r["info"]
    cuts = info.get("pre_cuts") or []
    attempts = info.get("attempts") or []
    return dict(
        discard=info.get("discard", 0 if r["backend"] == "identity" else None),
        pre_tail=sum(cuts[-1]["tails"]) if cuts else None,
        compression=info.get("compression"),
        pre_shift=cuts[-1]["shift"] if cuts else None,
        matvecs=sum(x.get("matvecs", 0) for x in attempts + [info]),
        retries=len(attempts),
        trials=len(info.get("trials", [])),
        exposure=(info.get("exposures") or [None])[-1],
    )


def point(score):
    assert assess(score["raw"], score["radius"]).items() <= score.items()
    return dict(
        raw=score["raw"],
        radius=score["radius"],
        lower=score["lower"],
        upper=score["upper"],
        status=score["point"],
        norm=score["norm"],
        skew=score["skew"],
    )


def events(c, m, ref, kicks):
    tag = c + "-" + m
    logdata = read(log(tag))
    scores = read(scored(tag))
    assert scores["source_log"] == sha(log(tag))
    cfg = read(DATA / "plan.json")["configs"][c]
    assert cfg["digest"] == logdata["input"] == scores["input"]["digest"]
    assert cfg["schedule_sha256"] == logdata["schedule_sha256"]
    cols = dict(case=c, method=m)
    zero = dict(k=0, layer=0, j=-1)
    rows = [
        dict(
            **cols,
            event=-1,
            **zero,
            op="input",
            **point(scores["input"]),
            wall=0.0,
            cpu=0.0,
            rss=0.0,
            bond=max(logdata["initial"]),
        ),
        dict(
            **cols,
            event=0,
            **zero,
            op="conversion",
            **point(scores["rows"][0]),
            **logdata["setup"],
            bond=max(logdata["converted"]),
        ),
    ]
    prior = logdata["entered"]
    assert prior == scores["rows"][0]["digest"]
    for a in logdata["calls"]:
        i = a["event"]
        obs = ref[i - 1]
        assert i == len(rows) - 1 and a["input"] == prior
        e = {k: a[k] for k in ("event", "k", "layer", "j", "op")}
        assert e.items() <= obs.items()
        r = dict(
            **cols,
            **e,
            wall=a["wall"],
            cpu=a["cpu"],
            rss=a["rss"],
            backend=a["backend"],
            before_bond=rows[-1]["bond"],
            **footprint(a),
        )
        rows.append(r)
        if "output" not in a:
            r.update(status=logdata["stop"], raw=None)
            assert i == len(logdata["calls"]) and logdata["stop"] != "complete"
            continue
        grade = scores["rows"][i]
        assert i == grade["event"] and a["output"] == grade["digest"]
        prior = a["output"]
        r.update(**point(grade), bond=max(a["bonds"]))
        if r["op"] == "kick":
            j = r["j"]
            bonds = logdata["calls"][i - 2]["bonds"]
            kicks.append(
                dict(
                    **cols,
                    **e,
                    **grade["audit"],
                    before=r["before_bond"],
                    after=r["bond"],
                    before_left=bonds[j],
                    before_right=bonds[j + 1],
                    after_left=a["bonds"][j],
                    after_right=a["bonds"][j + 1],
                )
            )
        elif m == "lift":
            w = a["info"]["width"]
            l = a["info"]["left"]
            assert l == start(N, r["j"], 3, w)
            x, t = obs[f"L{w}"], obs[f"e{w}"]
            r.update(width=w, left=l, actual=x, eactual=t, band=band(x - t, x + t))
    running = wall = cpu = 0.0
    good = True
    for r in rows:
        wall += r["wall"]
        cpu += r["cpu"]
        running = max(running, r.get("upper", 0))
        r.update(
            cumulative_cpu=cpu, cumulative_wall=wall, running_guarded=running, diagnostic=not good
        )
        good = good and r["status"] == "pass"
    assert wall == logdata["elapsed"] and cpu == logdata["cpu_sum"]
    return rows


def summary(c, m, rows):
    output = [r for r in rows if r["raw"] is not None]
    first = next((r for r in rows if r["status"] != "pass"), None)
    prefix = rows[rows.index(first) - 1] if first else rows[-1]
    peak = max(output, key=lambda x: x["raw"])
    complete = output[-1]["event"] == 29

    def find(status):
        return next((r["event"] for r in rows if r["status"] == status), None)

    actual = [x for x in rows if "actual" in x]
    return dict(
        case=c,
        method=m,
        stop=read(log(c + "-" + m))["stop"],
        passed=complete and not first,
        attempted=rows[-1]["event"],
        accepted=output[-1]["event"],
        accepted_baths=output[-1]["k"],
        prefix=prefix["event"],
        prefix_baths=prefix["k"],
        first_bad=first and first["event"],
        first_status=first and first["status"],
        first_miss=find("miss"),
        first_uncertain=find("uncertain"),
        peak_event=peak["event"],
        raw_peak=peak["raw"],
        guarded_peak=peak["upper"],
        last_raw=output[-1]["raw"],
        last_guarded=output[-1]["upper"],
        final_raw=output[-1]["raw"] if complete else None,
        final_guarded=output[-1]["upper"] if complete else None,
        wall=rows[-1]["cumulative_wall"],
        cpu=rows[-1]["cumulative_cpu"],
        rss_mib=max(r["rss"] for r in rows),
        peak_bond=max(r["bond"] for r in output),
        peak_post_event_bond=max((r["bond"] for r in output[2:]), default=None),
        max_kick_discard=max((r["discard"] for r in output if r["op"] == "kick"), default=None),
        max_bath_discard=max(
            (r["discard"] for r in output if r["op"] == "bath" and r["discard"] is not None),
            default=None,
        ),
        max_pre_shift=max(
            (r["pre_shift"] for r in rows if r.get("pre_shift") is not None), default=None
        ),
        max_retraction=max(
            (r["compression"] for r in rows if r.get("compression") is not None), default=None
        ),
        max_actual_upper=max((r["actual"] + r["eactual"] for r in actual), default=None),
    )


def layers(c, ref, runs):
    v, p = CASES[c]
    for w in (4, 6):
        for l in range(1, 6):
            b = [r for r in ref if r["layer"] == l and r["op"] == "bath"]
            key = f"L{w}"
            rad = f"e{w}"
            best = max(b, key=lambda x: x[key])
            lo = max(x[key] - x[rad] for x in b)
            hi = max(x[key] + x[rad] for x in b)
            end = min(6 * l, 29)

            def peak(m):
                a = runs[m]
                return (
                    a[end + 1]["running_guarded"]
                    if len(a) > end + 1 and a[end + 1]["raw"] is not None
                    else None
                )

            yield dict(
                case=c,
                v=v,
                p=p,
                drive="kick",
                width=w,
                layer=l,
                maximum=best[key],
                j=best["j"],
                radius=best[rad],
                possible_j="|".join(str(x["j"]) for x in b if x[key] + x[rad] >= lo),
                lower=lo,
                upper=hi,
                large_count=sum(x[key] - x[rad] >= 0.1 for x in b),
                small=hi <= 1e-4,
                band=band(lo, hi),
                lift_guarded=peak("lift"),
                siip_guarded=peak("siip"),
                siip_source=c + "-siip",
                observer="noncommuting_drive.observer",
                event=best["event"],
                k=best["k"],
                max_change=max(x["change"] for x in b),
            )


def fresh(c, m, runs, ref):
    for i, widths in select(c, m).items():
        tag = f"fresh-{c}-{m}-{i}"
        r = read(log(tag))
        scores = read(scored(tag))
        assert scores["source_log"] == sha(log(tag))
        x = r["calls"][0]
        assert i == x["event"] and scores["start"] == i - 1 and len(r["calls"]) == 1
        fresh = point(scores["rows"][1]) if "output" in x else dict(status=r["stop"])
        b = ref[i - 1]
        continuous = runs[m][i + 1] if len(runs[m]) > i + 1 else {}
        yield dict(
            case=c,
            method=m,
            event=i,
            k=b["k"],
            layer=b["layer"],
            j=b["j"],
            L4=b["L4"],
            L6=b["L6"],
            peak_widths="|".join(map(str, widths)),
            input_error=scores["input"]["raw"],
            conversion_error=scores["rows"][0]["raw"],
            **fresh,
            continuous_pre=runs[m][i].get("raw") if len(runs[m]) > i else None,
            continuous_post=continuous.get("raw"),
            continuous_status=continuous.get("status"),
            width=x["info"].get("width"),
            discard=x["info"].get("discard"),
            wall=r["elapsed"],
            cpu=r["cpu_sum"],
            rss_mib=x["rss"],
            input_bond=max(r["initial"]),
            output_bond=max(x.get("bonds", []), default=None),
        )


def comparisons(c, runs, stats):
    last = min(r["prefix"] for r in stats)
    out = dict(case=c, through=last, baths=runs["lift"][last + 1]["k"])
    for m in METHODS:
        r = runs[m][last + 1]
        out[m + "_cpu"] = r["cumulative_cpu"]
        out[m + "_wall"] = r["cumulative_wall"]
    return out


def regimes(rows):
    for c in dict.fromkeys(x["case"] for x in rows):
        for w in [4, 6]:
            group = [x for x in rows if x["case"] == c and x["width"] == w]
            assert len(group) == 5
            lower = max(x["lower"] for x in group)
            upper = max(x["upper"] for x in group)
            yield dict(
                case=c,
                width=w,
                lower=lower,
                upper=upper,
                band=band(lower, upper),
                large_events=sum(r["large_count"] for r in group),
                large_layers=sum(r["band"] == "large" for r in group),
                later_large_layers=sum(r["band"] == "large" and r["layer"] > 1 for r in group),
                small_layers=sum(r["small"] for r in group),
                intermediate_layers=sum(r["band"] == "middle" for r in group),
                uncertain_layers=sum(r["band"] == "uncertain" for r in group),
            )


def build(verify=False):
    check()
    out = {k: [] for k in ("reference", "events", "summary", "layers", "kicks", "fresh", "matched")}
    for c in ORDER:
        ref = read(path(c))["rows"]
        for r in ref:
            if r["op"] == "bath":
                for w in [4, 6]:
                    x, t = r[f"L{w}"], r[f"e{w}"]
                    r[f"band{w}"] = band(x - t, x + t)
            out["reference"].append(dict(case=c, **r))
        runs = {m: events(c, m, ref, out["kicks"]) for m in METHODS}
        stats = [summary(c, m, runs[m]) for m in METHODS]
        out["summary"].extend(stats)
        out["layers"].extend(layers(c, ref, runs))
        out["matched"].append(comparisons(c, runs, stats))
        for m in METHODS:
            out["events"].extend(runs[m])
            out["fresh"].extend(fresh(c, m, runs, ref))
    out["layers"].extend(archive.rows())
    out["regimes"] = list(regimes(out["layers"]))
    for name, rows in out.items():
        table(name, rows, verify)


if __name__ == "__main__":
    build("--check" in sys.argv)
