"""Audit only the new tables, including all endpoint clocks and intervals."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "3381727c94cfd3f2a01093a2514509067162e342"
SUITES = ("short", "long", "spatial", "historical")
CLOCKS = {"seconds", "setup", "observer", "reference_seconds"}


def expected():
    # Independent inventory. Do not let a change to the producer silently
    # delete an entire workload, a required preparation, or a supplied clock.
    short = [("SWSSB", 16, prep, 0.0, 1.0) for prep in ("seeded", "edges", "iid", "pair")]
    short += [("S120", n, prep, 0.0, 1.0) for n in (8, 10) for prep in ("biased", "fair")]
    short += [("S120", 10, prep, 0.0, 1.0) for prep in ("pair", "quench")]
    short += [("S120", 10, "polarized", x, y) for x, y in ((0.01, 0.02), (0.125, 0.25))]
    short += [("pump", n, "thermal", t, t + 0.5) for n in (64, 128, 256) for t in (0.125, 1.0, 4.0)]
    short += [("pump", n, prep, 0.0, 0.5) for n in (64, 128, 256) for prep in ("pair", "vacuum")]
    long = [("SWSSB", 16, "", 8.0), ("S120", 10, "0.0", 8.0), ("S120", 10, "1.0", 8.0)]
    long += [("pump", n, g, 8.0) for n in (64, 256) for g in ("0.0", "1.0")]
    return dict(
        short=short,
        long=long,
        historical=[long[0], ("S120", 10, "1.0", 0.125)],
        spatial=[
            (16, 4.0, 24, 1),
            (16, 4.0, 24, 2),
            (32, 4.0, 32, 1),
            (64, 4.0, 40, 1),
            (16, 1.0, 24, 1),
        ],
    )


def key(suite, row):
    n = int(row["n"])
    if suite == "spatial":
        return n, float(row["start"]), int(row["cap"]), int(row["width"])
    assert row["method"] == ("controlled" if suite == "historical" else "extended")
    if suite == "short":
        return row["model"], n, row["prep"], float(row["start"]), float(row["end"])
    return row["model"], n, row["gamma"], float(row["end"])


def checkpoints(suite, case):
    if suite == "spatial":
        return [case[1] + j / 8 for j in range(5)]
    family, _, prep, *clocks = case
    if family == "SWSSB":
        return [j / 4 for j in range(1 + int(4 * case[-1]))]
    if suite == "short":
        t0, end = clocks
        if prep == "quench":
            return [0.01, 0.02] + [i / 8 for i in range(1, 9)]
        if family == "pump":
            return [0.001 if prep == "vacuum" else t0] + [t0 + i / 8 for i in range(1, 5)]
        return [t0] + [j / 8 for j in range(1, 8) if t0 < j / 8 < end] + [end]
    opening = [0.01, 0.02] if family == "S120" else [0.001]
    return opening + [i / 8 for i in range(1, 1 + int(8 * case[-1]))]


def check_path(suite, case, run, group):
    times = [float(x["t"]) for x in group]
    required = checkpoints(suite, case)
    assert set(required) <= set(times)
    assert times[0] == required[0] and times[-1] == required[-1]
    assert len(group) == int(run["steps"]) + 1 and all(a < b for a, b in zip(times, times[1:]))
    assert 0 <= int(run["missed"]) <= int(run["forces"])
    assert float(run["seconds"]) > 0 and float(run["setup"]) >= 0
    if suite == "spatial":
        errors = [float(x["upper"]) for x in group]
        assert times == required and int(run["forces"]) == 12
        assert (int(run["iterations"]), float(run["rtol"]), int(run["ref_bond"])) == (
            32 if case[1] == 1.0 else 16,
            1e-6 if case[1] == 1.0 else 2e-4,
            96 if case[0] == 16 else 128,
        )
        for row in group:
            assert row["resolved"] == "True" and float(row["target"]) == 0.01
            assert row["reference_bond"] == run["ref_bond"]
            lo, hi = float(row["lower"]), float(row["upper"])
            assert 0 <= lo <= hi and hi - lo <= 2 * float(row["reference_radius"]) + 1.0e-14
        assert max(errors) == float(run["peak_upper"]) and errors[0] == float(run["initial_upper"])
        assert max(float(x["lower"]) for x in group) == float(run["peak_lower"])
    else:
        errors = [float(x["error"]) for x in group]
        assert max(errors) == float(run["peak"]) and errors[-1] == float(run["final"])
        assert times[errors.index(max(errors))] == float(run["peak_t"])
        assert int(run["forces"]) >= 4 * int(run["steps"])
    assert all(0 <= e <= 2 for e in errors)
    assert (max(errors) < 0.01) == (suite != "historical"), case
    return errors


def read(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            if k not in ("model", "prep", "method", "resolved") and (k != "gamma" or v):
                assert math.isfinite(float(v)), (path, k, v)
    return rows


def check_folder(folder):
    metadata = json.loads((folder / "run.json").read_text())
    assert metadata["role"] == folder.name and metadata["base"] == BASE
    if folder.name == "baseline":
        assert metadata["checkout_at_run"] == BASE
    assert set(metadata["threads"].values()) == {1}
    files = {s + x + ".csv" for s in SUITES for x in ("", "_endpoints")}
    assert files == set(metadata["tables"])
    for name in files:
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == metadata["tables"][name]
    paths = {}
    for suite, inventory in expected().items():
        runs = read(folder / (suite + ".csv"))
        assert Counter(key(suite, r) for r in runs) == Counter(inventory)
        groups = defaultdict(list)
        for row in read(folder / (suite + "_endpoints.csv")):
            groups[key(suite, row)].append(row)
        assert set(groups) == set(inventory)
        for r in runs:
            case = key(suite, r)
            group = groups[case]
            errors = check_path(suite, case, r, group)
            paths[suite, case] = (r, group, errors)
    return metadata, paths


def backend(suite, case):
    if suite == "spatial":
        return "pump MPO"
    return dict(SWSSB="SWSSB TT", S120="S120 MPO", pump="pump Gaussian")[case[0]]


def compare(out=HERE):
    base, before = check_folder(out / "baseline")
    current, after = check_folder(out / "candidate")
    for k in ("controller", "seed", "machine", "python", "numpy", "scipy", "threads"):
        assert base[k] == current[k], k
    # The original solver now exposes an optional timing callback. These
    # replays leave it unset, as existing callers do.
    old, new = base["sources"], current["sources"]
    assert old.keys() == new.keys()
    changed = {name for name in old if old[name] != new[name]}
    assert changed <= {"transition_tdvp/loss_siip/integrate.py"}
    assert len(before) == len(after) == 41
    data = []
    for (suite, case), (r, group, errors) in before.items():
        q, other, new = after[suite, case]

        # These paths intentionally preserve the backend. Check every saved
        # non-clock field including opening errors and Krylov counters.
        def numerical(row):
            return {k: v for k, v in row.items() if k not in CLOCKS}

        assert numerical(r) == numerical(q), case
        assert list(map(numerical, group)) == list(map(numerical, other)), case
        data.append(
            dict(
                suite=suite,
                case="/".join(map(str, case)),
                backend=backend(suite, case),
                steps=r["steps"],
                peak_base=max(errors),
                peak_candidate=max(new),
                peak_t=group[errors.index(max(errors))]["t"],
                final=new[-1],
                max_difference=max(abs(x - y) for x, y in zip(errors, new)),
                base_seconds=r["seconds"],
                candidate_seconds=q["seconds"],
                status="pass" if max(new) < 0.01 else "historical failure",
            )
        )
    groups = ["SWSSB TT", "S120 MPO", "pump Gaussian", "pump MPO"]
    data.sort(key=lambda x: (x["suite"] == "historical", groups.index(x["backend"])))
    return [dict(case_number=i, **r) for i, r in enumerate(data, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    out = parser.parse_args().out
    rows = compare(out)
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for s in SUITES:
        selected = [r for r in rows if r["suite"] == s]
        print(
            s,
            len(selected),
            "paths,",
            sum(1 + int(r["steps"]) for r in selected),
            "scored endpoints, max",
            max(r["peak_candidate"] for r in selected),
        )


if __name__ == "__main__":
    main()
