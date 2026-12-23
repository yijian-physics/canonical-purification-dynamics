"""Check frozen jobs and generate machine-linked comparisons from the signed grades."""

from .tables import read_tab, BASE
from .run import PLAN, HERE, score, trace, read, sha, tag, jobs
import csv, sys


def num(x):
    return f"{float(x):.4g}"


def pct(x):
    return f"{float(x) * 100:.4f}%"


def interval(q, field):
    m, lo, hi = (num(q[field + post]) for post in ("", "_min", "_max"))
    return m if q["trials"] == "1" else f"{m} ({lo}–{hi})"


def key(a):
    return a["source"], a["case"], int(a["D"]), a["method"], a["policy"]


def lookup():
    data = read_tab("results.csv")
    return {key(a): a for a in data if a["rep"] == "1"}, {
        key(a): a for a in read_tab("timings.csv")
    }


def description(x):
    if x["status"] == "pass":
        return pct(x["peak"])
    if x["stop"] == "complete":
        return f"{x['status']} {x['first']} ({pct(x['peak'])})"
    return f"{x['stop']} after {x['last']}" + (f", miss {x['miss']}" if x["miss"] else "")


def tables():
    x, t = lookup()
    out = [
        "# Cross-checked comparisons",
        "",
        "Errors are guarded maxima. Times are CPU and elapsed seconds per solver run. Parentheses in timing columns enclose the observed range around the median. Peak memory is in MiB. All timed comparisons exclude preparation and grading. A prefix after an accuracy failure is diagnostic only.",
        "",
        "## First 75 sweeps",
        "",
        "Every run starts at the prepared input. Both baths have 300 elementary maps and 74 kicks. Earlier methods here are fresh attempts with the same resource ceiling.",
        "",
        "| V | p | Method | Earlier outcome | New peak | Full passes | CPU s | Wall s | RSS |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    saved = []
    for s in ("uniform", "half"):
        for c in ("9b" + s, "9d" + s):
            for m, old, name in (("lift", "tail1500", "Lift"), ("siip", "published", "S-II-P")):
                k = ("block", c, 75, m, "full")
                a = x[k]
                u = t[k]
                b = x["old" if s == "uniform" else "strongold", c, 75, m, old]
                out.append(
                    f"| {a['v']} | {a['p']} | {name} | {description(b)} | {pct(u['worst_peak'])} | {u['passed']}/{u['trials']} | {interval(u, 'cpu')} | {interval(u, 'wall')} | {interval(u, 'rss')} |"
                )
                saved.append((name, a))
    out += [
        "",
        "## Bath response and work",
        "",
        "The ratio uses the raw endpoint error divided by the omission distance. Z errors are Euclidean distances across sites. Counts refer to bath events, including accepted width across multiple iterations. A carry returns the unchanged state and advances the residual. Rejected proposals can also yield identity updates.",
        "",
        "| V | p | Method | Omit | Final upper | Ratio | Z signal | Z error | Z vs omission | Carries | Width | Whole | Max layers | Peak center bond |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, a in saved:
        out.append(
            f"| {a['v']} | {a['p']} | {m} | {pct(a['omitted'])} | {pct(a['last_upper'])} | {num(a['last_ratio'])} | {num(a['z_signal'])} | {num(a['z_error'])} | {num(a['z_omitted_error'])} | {a['carry']} | {a['width']} | {a['whole']} | {a['depth']} | {a['chi']} |"
        )
    out += [
        "",
        "## Five-sweep trials",
        "",
        "Each cell shows the first trial. Budget and storage indicate a stopped trajectory. Per-event results, subsequent repetitions and all timing ranges are in [results.csv](data/results.csv) and [timings.csv](data/timings.csv). The last column gives a separate 1,200-second allowance where available.",
        "",
        "| N | V | p | Baths | Lift | CPU s | S-II-P | CPU s | Longer attempt |",
        "|---:|---:|---:|---:|---|---:|---|---:|---|",
    ]
    for n in (9, 11, 13, 19, 31, 47, 63):
        for s in ("weak", "half"):
            for y in "bd" if n <= 13 else "b":
                c = str(n) + y + s
                src = "block" if n == 9 else "stream"
                a = x[src, c, 5, "lift", "full" if n == 9 else "tail1500"]
                b = x[
                    src,
                    c,
                    5,
                    "siip",
                    "full" if n == 9 else ("short" if s == "weak" else "published"),
                ]
                extra = x.get(("old", c, 5, "siip", "short"))
                out.append(
                    f"| {n} | {a['v']} | {a['p']} | {a['baths']} | {description(a)} | {num(a['cpu'])} | {description(b)} | {num(b['cpu'])} | {description(extra) if extra else ''} |"
                )
    for section, title in (
        ("control", "Controls and extensions"),
        ("effect", "Interacting ablations"),
    ):
        out += [
            "",
            "## " + title,
            "",
            "A split endpoint job returns only 24 physical boundaries. All other split jobs owe 324 outputs. Refinements count retained fine solutions out of all retried physical events. Errors and times refer to trial one.",
            "",
            "| Case | D | Method | Policy | Outputs | Status | First miss | Peak | CPU s | RSS | Refinements |",
            "|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|",
        ]
        for k, a in x.items():
            src, c, d, m, u = k
            if src != "block":
                continue
            control = (
                c.endswith(("zero", "forty", "merged", "split")) or d == 100 or c == "transfer"
            )
            if (
                section == "control"
                and not control
                or section == "effect"
                and (control or not c.startswith("9d") or c == "9dhalf" and d != 5)
            ):
                continue
            out.append(
                f"| {c} | {d} | {m} | {u} | {a['outputs']} | {a['status']} | {a['miss']} | {pct(a['peak'])} | {num(a['cpu'])} | {num(a['rss'])} | {a['refined']}/{a['retry']} |"
            )
    return "\n".join(out) + "\n"


def eligibility():
    rows = read_tab("results.csv")
    plan = read(PLAN)
    cmi = {(a["case"], int(a["D"])): a for a in read_tab("cmi.csv")}
    assert all(a["status"] == "complete" for a in cmi.values())
    assert len(cmi) == 35
    for c in ("9buniform", "9duniform"):
        ref = cmi[c, 75]
        assert float(ref["omitted"]) - float(ref["omit_radius"]) > 0.01 and ref["small"] == "True"
        assert int(ref["groups"]) == 374 and int(ref["baths"]) == 300
    for j in jobs():
        t = tag(j)
        h = read(trace(t))
        assert h["start"] >= plan["start"] and h["plan"] == sha(PLAN)
        assert score(t).exists()
        assert all(q["rss"] <= plan["rss"] for q in h["calls"] if h["stop"] == "complete")
        for q in h["calls"][1:]:
            assert abs(q["normal"]) < 1e-10 and q["herm"] < 1e-10
            for stage in [q, *q.get("attempts", [])] + ([q["substep"]] if "substep" in q else []):
                for trial in stage["it"]:
                    for f in trial.get("fits", []):
                        assert f["unitarity"] < 1e-9 and f["norm_drift"] < 1e-9
                    if j[2] == "siip":
                        n = int(cmi[j[0], j[1]]["n"])
                        assert trial["active"] <= 4**n // 2 + 2**n
    assert len([x for x in rows if x["source"] == "block"]) == len(plan["jobs"])
    matched = set()
    for c, d in cmi:
        for m in ("lift", "siip"):
            runs = [
                a
                for a in rows
                if a["case"] == c
                and int(a["D"]) == d
                and a["method"] == m
                and (a["source"] == "block" and a["policy"] == "full" or a["source"] == "stream")
            ]
            assert runs and all(a["status"] and a["graded"] == a["outputs"] for a in runs)
            if any(a["pass_full"] == "True" for a in runs):
                matched.add((c, d, m))
    with (BASE / "summary.csv").open() as f:
        past = list(csv.DictReader(f))
    winners = []
    for m in ("lift", "siip"):
        hist = {
            a["case"]
            for a in past
            if a["method"] == m
            and a["policy"] in ("tail1500", "short", "published")
            and a["n"] in ("9", "11")
            and a["case"].endswith(("weak", "half"))
            and a["D"] == "5"
            and a["passed"] == "True"
        }
        preserved = all((c, 5, m) in matched for c in hist)
        trials = [
            a
            for a in rows
            if a["method"] == m
            and a["case"].endswith("uniform")
            and a["D"] == "75"
            and a["source"] == "block"
            and a["policy"] == "full"
        ]
        improves = len(trials) == 6 and all(
            a["pass_full"] == "True" and a["outputs"] == "374" for a in trials
        )
        previous = [a for a in rows if a["method"] == m and a["source"] == "old" and a["D"] == "75"]
        improves &= len(previous) == 2 and all(a["pass_full"] == "False" for a in previous)
        if preserved and improves and ("transfer", 3, m) in matched:
            winners.append(m)
        print(
            m,
            "replicated",
            improves,
            "retained primary core",
            preserved,
            "reviewed passes",
            sorted(hist),
        )
    assert winners, "No single method meets publication threshold"
    print("Numerical criterion met by", winners)


def check_report():
    """Independently check numerical headline rows, including the labels of their units."""
    data, t = lookup()
    r = (HERE / "REPORT.md").read_text()
    intro = (HERE / "README.md").read_text()
    for c in ("9buniform", "9duniform", "9bhalf", "9dhalf"):
        k = [("block", c, 75, m, "full") for m in ("lift", "siip")]
        results = [t[q] for q in k]
        assert all(q["trials"] == "3" and q["passed"] == "3" for q in results)
        peaks = " | ".join(pct(q["worst_peak"]) for q in results)
        cpu = [format(float(q["cpu"]), ".1f") for q in results]
        if "uniform" in c:
            om = pct(data[k[0]]["omitted"])
            assert f"| {om} | {peaks} | {cpu[0]} | {cpu[1]} |" in r
            assert f"| {om} | {peaks} | {cpu[0]} s | {cpu[1]} s |" in intro
            assert all(data[q]["outputs"] == "374" and data[q]["chi"] for q in k)
            assert data[k[0]]["width"] == "7" and data[k[0]]["whole"] == "0"
        else:
            assert f"| {peaks} | {data[k[0]]['whole']} | {cpu[0]} / {cpu[1]} |" in r
    for c in ("9buniform", "9duniform"):
        for m in ("lift", "siip"):
            ext = data["block", c, 100, m, "full"]
            assert pct(ext["peak"]) in r and ext["status"] == "pass" and ext["outputs"] == "499"
    for f in HERE.glob("*.md"):
        import re

        for link in re.findall(r"\]\(([^ )]+)\)", f.read_text()):
            if "://" not in link:
                assert (HERE / link.split("#")[0]).exists(), (f, link)
    print("Report values and local links verified")


def manifest(check):
    target = HERE / "SHA256SUMS"
    files = sorted(
        p
        for p in HERE.rglob("*")
        if p.is_file() and p != target and "__pycache__" not in p.parts and p.name != ".DS_Store"
    )
    assert not any(
        p.suffix in (".npz", ".npy", ".pyc") or p.stat().st_size > 15 * 1024**2 for p in files
    )
    text = "".join(f"{sha(f)}  {f.relative_to(HERE)}\n" for f in files)
    if check:
        assert target.read_text() == text
    else:
        target.write_text(text)
    print(len(files), "archive hashes verified" if check else "archive hashes recorded")


if __name__ == "__main__":
    op = sys.argv[1]
    if op in ("seal", "hash"):
        manifest(op == "hash")
    else:
        eligibility()
        file = HERE / "TABLES.md"
        if op == "write":
            file.write_text(tables())
        elif op == "check":
            assert file.read_text() == tables()
            check_report()
