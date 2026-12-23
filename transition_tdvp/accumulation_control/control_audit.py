"""Compare new control logs and observer tables with both published studies."""

import argparse
import csv
from collections import Counter, defaultdict

from .design import CONTROL, DEV, HERE, JOBS, OUT, RETEST, raw, read, sha


def table(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def reference(key, method):
    if method == "depth":
        return ("hold-" + key, "siip") if key in RETEST else None
    if method not in ("lift", "siip"):
        return None
    job = JOBS[key]
    if job["kind"] == "length" and job["n"] >= 13 and job["case"] == "c":
        return "long" + job["source"], method
    return key.removesuffix("-one"), method


def matches(a, b, fields, context):
    for field in fields.split():
        f, g = field.split("/") if "/" in field else (field, field)
        assert a[f] == b[g], (context, field, a[f], b[g])


def verify_nine(rows, method, original):
    """Original N=9 grader expresses signed errors in percent and lacks observer radii."""
    assert len(rows) == 5
    for row in rows[1:]:
        r = original[row["case"], row["k"]]
        matches(row, r, "j q/p", row["run"])
        for field, old in (("L4", "loss4"), ("L6", "loss6"), ("actual", "interval_loss")):
            if field != "actual" or method == "lift":
                assert abs(float(row[field]) - float(r[old])) < 1.0e-9
        assert abs(float(row["raw"]) - float(r[method + "_error_pct"]) / 100) < 1.0e-8
        assert (row["first"] == "1") == (r[method + "_first_miss"] == "True")
        assert (row["prefix"] == "pass") == (r[method + "_prefix_pass"] == "True")
        assert (row["diagnostic"] == "1") == (r[method + "_post_miss"] == "True")
        if method == "lift":
            matches(row, r, "width/interval_width left/interval_left", row["run"])


def audit(full):
    for manifest in ("plan.sha256", "frozen.sha256"):
        for line in (HERE / manifest).read_text().splitlines():
            digest, path = line.split()
            assert sha(HERE.parents[1] / path) == digest, path
    original = {
        (r["case"], r["k"]): r for r in table(CONTROL.parent / "unified_four_regimes/per_map.csv")
    }
    past = {(r["run"], r["method"], r["depth"]): r for r in table(CONTROL / "summary.csv")}
    prior = {(r["run"], r["method"], r["event"]): r for r in table(CONTROL / "per_map.csv")}
    events = defaultdict(list)
    for r in table(OUT / "per_map.csv"):
        if r["tag"] == "main" and reference(r["run"], r["method"]):
            events[r["run"], r["method"]].append(r)
    checked, counts = set(), Counter()
    for row in table(OUT / "summary.csv"):
        key, method = arm = row["run"], row["method"]
        if row["tag"] != "main" or not (ref := reference(*arm)):
            continue
        if (old := past.get((*ref, row["depth"]))) is None:
            continue
        assert arm not in checked and int(row["depth"]) == JOBS[key]["depth"]
        checked.add(arm)
        run = read(raw(*arm))
        archived = read(CONTROL / "runs" / f"{ref[0]}-{ref[1]}-1.gz")
        matches(run, archived, "input entered", arm)
        if method == "depth":
            matches(run, archived, "resolved/options", arm)
        shared_outputs = 0
        for a, b in zip(run["calls"], archived["calls"]):
            if "output" in a and "output" in b:
                matches(a, b, "event k layer j input output", (arm, a["event"]))
                shared_outputs += 1
        counts["matched output hashes"] += shared_outputs
        rows = events[arm]
        assert len(rows) == int(row["graded"]) + 1
        for i, r in enumerate(rows):
            assert i == int(r["event"])
            if (b := prior.get((*ref, str(i)))) is None:
                assert old["complete"] == "0" and int(r["k"]) > int(old["last_map"])
                break
            matches(
                r,
                b,
                "k j layer index point first prefix diagnostic raw radius lower upper",
                (arm, i),
            )
            # The older table copied the lift support into the S-II-P rows as well.
            if method == "lift":
                matches(r, b, "width left", (arm, i))
            fields = ("L4", "L6", "actual") if method == "lift" else ("L4", "L6")
            for f in fields:
                if r[f] or b[f]:
                    assert abs(float(r[f]) - float(b[f])) < 1.0e-10, (arm, i, f, r[f], b[f])
            counts["matched grades"] += 1
        matches(row, old, "planned_q/q n/N t v/V input_bond", arm)
        if row["complete"] == old["complete"] == "1":
            assert shared_outputs == int(row["graded"]) == len(run["calls"]), arm
            matches(
                row,
                old,
                "last_map status first/first_nonpass miss/first_miss first_event peak guarded/max_upper final",
                arm,
            )
            counts["matched complete summaries"] += 1
        else:
            counts["censored comparisons"] += 1
        if method != "depth" and (key in DEV or key in {"s11c-20", "r11c-one"}):
            assert row["complete"] == "1"
            counts["development and split arms"] += 1
            counts["development and split hashes"] += shared_outputs
        if key.startswith("r9") and key.endswith("-one"):
            verify_nine(rows, method, original)
            counts["original N9 arms"] += 1
        if method == "depth":
            assert row["complete"] == "1"
            assert row["miss"] == {"s9d-5": "19", "z9a": "18", "r13c": "23"}.get(key, "")
            counts["depth paths"] += 1
            counts["depth passes"] += row["status"] == "pass"
    if full:
        expected = {
            (k, m)
            for k, j in JOBS.items()
            for m in ("lift", "siip", "depth")
            if (ref := reference(k, m)) and (*ref, str(j["depth"])) in past
        }
        assert checked == expected, expected - checked
        assert counts["development and split arms"] == 10
        assert counts["development and split hashes"] == 2 * (20 + 25 + 25 + 100 + 5)
        assert counts["original N9 arms"] == 8
        assert counts["depth passes"] == 12 and counts["depth paths"] == 15
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--partial", action="store_true")
    mode.add_argument("--full", action="store_true")
    print(dict(audit(parser.parse_args().full)))
