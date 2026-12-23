"""Read the published measurements without importing a solver or evolving a state."""

import csv
import gzip
import json
import math
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "accumulation_control"
BASE = "e21c549a4d1cf14aaad92cd75b7032673dbfe3b4"
ORIGINAL = ("r11a", "r11b", "r11c", "r11d")
FIXED = ("low11b-0", "r11b", "low11d-0", "r11d")
RUNS = ORIGINAL + FIXED[::2]
METHODS = ("local", "seed")
SMALL, LARGE = 1e-4, 0.1
GUARD = 2e-6
POSITIONS = ("event", "k", "layer", "index", "j", "op", "q")
LOSSES = ("L4", "e4", "L6", "e6")
SCORE = ("raw", "radius", "lower", "upper", "point")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(records, fields):
    result = {}
    for r in records:
        key = tuple(r[f] for f in fields)
        require(key not in result, f"Duplicate {fields} at {key}")
        result[key] = r
    return result


def grade(raw, radius):
    require(math.isfinite(raw) and math.isfinite(radius) and min(raw, radius) >= 0, "Invalid score")
    lo, hi = max(0.0, raw - radius - GUARD), raw + radius + GUARD
    return lo, hi, "pass" if hi < 0.01 else "miss" if lo >= 0.01 else "uncertain"


def history(rows):
    """The common input precedes event zero. Rotations have their own event ID."""
    peak = None
    prefix = "pass"
    for r in rows:
        lo, hi, point = grade(r["raw"], r["radius"])
        require((lo, hi, point) == (r["lower"], r["upper"], r["point"]), "Score interval mismatch")
        first = prefix == "pass" and point != "pass"
        diagnostic = prefix != "pass"
        if prefix == "pass" or point == "miss":
            prefix = point
        if peak is None or hi > peak["upper"]:
            peak = r
        yield dict(
            r,
            prefix=prefix,
            first=int(first),
            diagnostic=int(diagnostic),
            raw_pct=100 * r["raw"],
            worst_pct=100 * peak["upper"],
            peak_event=peak["event"],
        )


def classify(rows, w):
    pairs = [(r[f"L{w}"], r[f"e{w}"]) for r in rows if r["op"] == "xx"]
    require(pairs and all(math.isfinite(x + e) and e >= 0 for x, e in pairs), "Invalid CMI series")
    lo = max(x - e for x, e in pairs)
    hi = max(x + e for x, e in pairs)
    if hi <= SMALL:
        band = "small"
    elif lo >= LARGE:
        band = "large"
    elif lo > SMALL and hi < LARGE:
        band = "middle"
    else:
        band = "uncertain"
    return {
        f"band{w}": band,
        f"peak{w}": max(x for x, _ in pairs),
        f"lower{w}": lo,
        f"upper{w}": hi,
    }


def protocol(key):
    case = key[5] if key.startswith("low") else key[-1]
    v = 0.5 if case in "cd" else 0.0
    t = math.log(2) if case in "bd" else 0.01
    q = 4e-5 if key.startswith("low") else 0.5 if case in "bd" else -math.expm1(-0.01)
    return dict(n=11, v=v, t=t, planned_q=q)


def check_map(row, q):
    i, layer, j = row["index"], row["layer"], row["j"]
    require(
        row["op"] == "xx"
        and 1 <= i <= 5
        and 1 <= layer <= 5
        and row["k"] == 5 * (layer - 1) + i
        and j == 2 * (i - 1)
        and row["q"] == q,
        f"Unexpected ascending sweep at event {row['event']}",
    )


def same(source, values, fields, label):
    for f in fields:
        expected, got = values[f], source[f]
        if isinstance(expected, float):
            got = float(got)
        require(str(got) == str(expected), f"{label} {f} differs: {got} vs {expected}")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def load_tables():
    events, summary = {}, {}
    for method, trace, index in (
        ("local", "per_map", "summary"),
        ("seed", "economy_events", "economy"),
    ):

        def selected(name):
            for r in read_csv(ARCHIVE / (name + ".csv")):
                if method == "seed":
                    if r["tag"] != "seed":
                        continue
                    key = r["parent"]
                else:
                    if r["method"] != "local" or r["tag"] != "main":
                        continue
                    key = r["run"]
                if key in RUNS:
                    yield dict(
                        r, source=r["run"], source_method=r["method"], run=key, method=method
                    )

        events[method] = unique(selected(trace), ("run", "event"))
        summary[method] = unique(selected(index), ("run",))
    require(events["local"].keys() == events["seed"].keys(), "Missing event partner")
    comparison = unique(
        (
            r
            for r in read_csv(ARCHIVE / "comparison.csv")
            if r["run"] in RUNS and r["method"] in METHODS
        ),
        ("run", "method"),
    )
    return events, summary, comparison


def trajectory(key, method, events, summary, comparison, files):
    """Cross-check the CSV against the corresponding score log, including input and conversion."""
    meta = protocol(key)
    source, arm = summary["source"], summary["source_method"]
    require(arm == ("local" if method == "local" else "projected"), "Unexpected archive method")
    log = ARCHIVE / "scores" / (source + ".gz")
    files.add(log)
    with gzip.open(log, "rt") as stream:
        doc = json.load(stream)
    require(doc["stop"] == "complete", f"{key} observer stopped")
    shared = dict(
        run=key, method=method, source=source, source_method=arm, tag=summary["tag"], **meta
    )
    common = doc["input"]
    records = [dict(**shared, event=-1, k=0, layer=0, index=0, j=-1, op="common", q=0.0, **common)]
    selected = [v for (name, _), v in events.items() if name == key]
    for i, r in enumerate(sorted(selected, key=lambda row: int(row["event"]))):
        ref = doc["rows"][i]
        require(i == ref["event"] and arm in ref, f"{key} nonconsecutive grade {i}")
        label = f"{key}/{method}/{i}"
        same(r, shared, ("run", "source", "source_method", "tag", "n", "v", "t"), label)
        same(r, ref, POSITIONS, label)
        same(r, ref[arm], SCORE, label)
        require(float(r["common_raw"]) == common["raw"], f"{label} input mismatch")
        require(int(r["depth"]) == 5 and int(r["M"]) == 25, label)
        # Preserve the actual CSV values and the original input event ID.
        record = dict(shared, op=r["op"], point=r["point"], q=float(r["q"]))
        record.update({f: int(r[f]) for f in ("event", "k", "layer", "index", "j")})
        record.update({f: float(r[f]) for f in SCORE[:-1]})
        if r["op"] == "xx":
            check_map(record, meta["planned_q"])
            require(r["backend"] == ("Local" if method == "local" else "midpoint"), label)
            same(r, ref, LOSSES + ("change",), label)
            record.update({f: float(r[f]) for f in LOSSES + ("change",)})
        else:
            require(r["op"] == ("input" if i == 0 else "rotate"), label)
        records.append(record)
    require(records[1]["op"] == "input" and records[1]["event"] == 0, "Missing conversion")
    rows = list(history(records))
    for r in rows[1:]:
        same(events[key, str(r["event"])], r, ("first", "prefix", "diagnostic"), key)
    maps = [r for r in rows if r["op"] == "xx"]
    complete = int(summary["complete"])
    require([r["k"] for r in maps] == list(range(1, len(maps) + 1)), "Missing or duplicated map")
    require(len(maps) <= 25 and (not complete or len(maps) == 25), "Incomplete sweep")
    first = next((r for r in rows if r["first"]), None)
    miss = next((r for r in rows if r["point"] == "miss"), None)
    peak = max(rows, key=lambda r: r["raw"])
    status = rows[-1]["prefix"]
    if not complete and status == "pass":
        status = "censored"
    stats = dict(
        **shared,
        complete=complete,
        graded=rows[-1]["event"],
        maps=len(maps),
        status=status,
        first=first["k"] if first else "",
        first_event=first["event"] if first else "",
        first_layer=first["layer"] if first else "",
        first_j=first["j"] if first else "",
        first_op=first["op"] if first else "",
        miss=miss["k"] if miss else "",
        last_pass=max((r["k"] for r in rows if r["prefix"] == "pass"), default=-1),
        worst=peak["k"],
        worst_event=peak["event"],
        peak=peak["raw"],
        guarded=max(r["upper"] for r in rows),
        final=rows[-1]["raw"],
        **classify(rows, 4),
        **classify(rows, 6),
    )
    common_fields = (
        "run",
        "method",
        "source",
        "n",
        "v",
        "t",
        "planned_q",
        "complete",
        "graded",
        "last_pass",
        "status",
        "first",
        "first_event",
        "worst",
        "peak",
        "guarded",
        "final",
        "band4",
        "band6",
    )
    same(comparison, stats, common_fields + ("maps",), "comparison")
    same(
        summary,
        stats,
        common_fields + ("miss", "worst_event", "peak4", "peak6", "upper4", "upper6"),
        source,
    )
    require(int(summary["last_map"]) == len(maps), "Summary length mismatch")
    return rows, stats


def pair_rows(left, right):
    """Use one physical observation per window, retaining both source estimates in events.csv."""
    groups = [unique(rows, ("run", "event")) for rows in (left, right)]
    require(groups[0].keys() == groups[1].keys(), "Unpaired events")
    spatial = []
    for key in sorted(groups[0]):
        a, b = (g[key] for g in groups)
        same(a, b, POSITIONS + ("n", "v", "t"), key)
        if a["op"] == "common":
            same(a, b, SCORE, key)
        if a["op"] != "xx":
            continue
        for w in ("4", "6"):
            delta = abs(a["L" + w] - b["L" + w])
            require(delta <= a["e" + w] + b["e" + w], f"{key} disjoint L{w} intervals")
        row = {f: a[f] for f in ("run", "n", "v", "t") + POSITIONS + LOSSES}
        row["j2"] = a["j"] + 2
        for r in (a, b):
            for f in ("source", "raw_pct", "point", "first", "diagnostic"):
                row[r["method"] + "_" + f] = r[f]
        spatial.append(row)
    return spatial


def central_rows(spatial, paths):
    """The center and end observations are different events in a given layer."""
    center = []
    for s in spatial:
        if s["j"] != 4:
            continue
        row = s.copy()
        for method, events in paths.items():
            end = next(
                (
                    e
                    for e in events
                    if e["op"] == "xx" and e["layer"] == s["layer"] and e["index"] == 5
                ),
                None,
            )
            if end is None:
                continue
            row["end_event"] = end["event"]
            row["end_k"] = end["k"]
            for f in ("worst_pct", "peak_event", "prefix", "diagnostic"):
                row[method + "_end_" + f] = end[f]
        center.append(row)
    return center


def collect():
    files = {
        ARCHIVE / name
        for name in (
            "per_map.csv",
            "economy_events.csv",
            "comparison.csv",
            "summary.csv",
            "economy.csv",
            "plan.json",
        )
    }
    ev, su, co = load_tables()
    plan = json.loads((ARCHIVE / "plan.json").read_text())["jobs"]
    data = {name: [] for name in ("events", "spatial", "central", "paths")}
    for key in RUNS:
        spec = plan[key]
        require(
            dict(n=spec["n"], v=spec["v"], t=spec["t"], planned_q=spec["q"]) == protocol(key),
            "Plan mismatch",
        )
        paths = {}
        for m in METHODS:
            rows, stats = trajectory(key, m, ev[m], su[m][key,], co[key, m], files)
            data["events"].extend(rows)
            data["paths"].append(stats)
            paths[m] = rows
        spatial = pair_rows(paths["local"], paths["seed"])
        center = central_rows(spatial, paths)
        data["spatial"].extend(spatial)
        data["central"].extend(center)
    archive_hash = {
        path: digest
        for digest, path in (
            line.split() for line in (ARCHIVE / "distribution.sha256").read_text().splitlines()
        )
    }
    hashes = {
        str(p.relative_to(HERE.parents[1])): sha256(p.read_bytes()).hexdigest()
        for p in sorted(files)
    }
    require(all(archive_hash[k] == v for k, v in hashes.items()), "Original archive changed")
    return data, dict(
        base=BASE,
        reviewed=BASE,
        base_branch="research/suppress-accumulation-lift-siip",
        original=ORIGINAL,
        fixed=FIXED,
        methods=METHODS,
        sha256=hashes,
    )


def write_data(folder, data, provenance):
    folder.mkdir(exist_ok=True, parents=True)
    for name, rows in data.items():
        with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            cols = list(dict.fromkeys(k for r in rows for k in r))
            out = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    (folder / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    write_data(HERE / "data", *collect())
