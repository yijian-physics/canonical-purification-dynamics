"""Recompute pass status and work/clock coverage from fresh crossing files."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from .crossing_grid import grid
from .sources import frozen_hash

TC = math.log(2.0)
TIMES = sorted(
    [0.001, 0.01, 0.2, TC, 1.0, 1.2] + [TC + d for d in (-0.1, -0.01, -0.001, 0.001, 0.01, 0.1)]
)
OUT = Path(__file__).with_name("crossing_data")
GUARD = 2.0e-6


def read(path, name):
    p = path / name
    with (gzip.open if name.endswith(".gz") else open)(p, "rt") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            if not v:
                continue
            try:
                value = float(v)
            except ValueError:
                continue
            assert math.isfinite(value), (path, k, v)
            row[k] = value
    assert rows
    return rows


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def audit_probe(path, n, v, steps, strict):
    records = read(path, "probes.csv")
    levels = read(path, "probe_steps.csv.gz")
    repeats = 3 if path.name.startswith("primary") else 1
    expected = {
        (t, s, m, r)
        for t in (0.001, TC)
        for s in ("isolated", "own")
        for m in ("candidate", "product", "lift")
        for r in range(repeats)
    }

    def key(r):
        return (r["t"], r["mode"], r["method"], r["trial"])

    assert {key(r) for r in records} == expected and len(records) == len(expected)
    for r in records:
        assert r["n"] == n and r["V"] == v and r["width"] == 4
        t = r["t"]
        if t == TC:
            assert abs(r["loss"] - 0.34776713) < 1.0e-7 and abs(r["optimum"] - 0.33740104) < 1.0e-7
        assert abs(r["in_cmi"] - r["out_cmi"] - r["loss"]) < 1.0e-8
        states = [x for x in levels if key(r) == key(x)]
        assert [x["idx"] for x in states] == list(range(len(states)))
        assert all(x["u"] < y["u"] for x, y in zip(states, states[1:]))
        assert abs(r["total_s"] - r["add_s"] - r["prep_s"]) < 1.0e-8
        assert max(x["error"] for x in states) == r["peak"] and r["final"] == states[-1]["error"]
        if r["mode"] == "own":
            pair = max(
                a["pair_error"]
                for a in steps
                if a["phase"] == "A" and a["t"] <= t or a["phase"] == "B" and a["t"] == t
            )
            assert abs(r["prep_upper"] - pair - 2 * GUARD) < 1.0e-10
            assert r["prep_s"] > 0
        else:
            assert r["prep_upper"] == 0 and r["prep_s"] == 0
        passed = (
            r["status"] == "complete"
            and r["peak"] + 2 * GUARD < 0.01
            and r["prep_upper"] < 0.01
            and states[-1]["u"] == 0.125
        )
        assert (r["passed"] == "True") == passed
        if r["method"] == "candidate":
            if strict:
                assert passed
            if passed:
                assert (
                    r["forces"] > 0
                    and r["steps"] == len(states) - 1
                    and r["backend"] not in ("frozen", "product-block")
                )
                assert states[0]["u"] == 0.0
    return records


def audit_case(path, n, v, mode, strict=True):
    (s,) = read(path, "summary.csv")
    assert s["n"] == n and s["V"] == v and s["mode"] == mode
    rows = read(path, "steps.csv.gz")
    calls = read(path, "calls.csv.gz")
    assert abs(sum(r["measured_s"] for r in calls) - s["total_s"]) < 0.02
    assert all(x["backend"] not in ("product-block", "frozen", "full", "Gaussian") for x in calls)
    assert sum(x["forces"] for x in calls) == s["forces"]
    assert sum(x.get("corrected", 0) or 0 for x in calls) == s["corrected"]
    assert sum(x["accepted"] for x in calls) + sum(x["det"] for x in rows) == s["accepted"]
    assert len(rows) == len(calls) + s["accepted"]
    assert all(x["error"] >= 0 and x["delta"] >= GUARD for x in rows)
    if n <= 9 or v == 0:
        expected = "physical" if n <= 9 else "bond-four"
        assert all(x["quality"] == expected and x["delta"] == GUARD for x in rows)
    else:
        # Recount the overlapping terms of each nested commutator directly
        # from the physical geometry, without importing the observer.
        dx = [(2.3, {j, j + 1}) for j in range(n - 1)]
        dz = [(1.6, {j}) for j in range(1, n, 2)] + [
            (2 * v, {j, j + 2}) for j in range(1, n - 2, 2)
        ]

        def bound(a, b):
            return sum(
                4 * ca * cb * cc
                for ca, sa in a
                for cb, sb in b
                for cc, sc in a
                if sa & sb and sc & sb
            )

        coefficient = bound(dz, dx) / 24 + bound(dx, dz) / 12
        for row in rows:
            radius = math.sqrt(min(2.0, coefficient * row["t"] ** 3)) + GUARD
            assert row["quality"] == "split bound" and abs(radius - row["delta"]) < 1.0e-12
    assert max(x["error"] + x["delta"] for x in rows) == s["upper"]
    assert max(x["error"] for x in rows) == s["peak"]
    worst = max(rows, key=lambda x: x["error"])
    assert (worst["phase"], worst["t"], worst["k"], worst["u"]) == (
        s["peak_phase"],
        s["peak_t"],
        s["peak_k"],
        s["peak_u"],
    )
    assert max(x["bond"] for x in rows) == s["bond"]
    assert s["passed"] == str(s["upper"] < 0.01 and s["status"] == "complete")
    a = [x for x in rows if x["phase"] == "A"]
    b = [x for x in rows if x["phase"] == "B"]
    assert a[0]["t"] == 0.0 and a[-1]["t"] == s["reached"]
    assert all(x["t"] < y["t"] for x, y in zip(a, a[1:]))
    assert max(r["error"] for r in a) == s["a_peak"] and a[-1]["error"] == s["a_final"]
    common = [x["error"] for x in a if x["t"] in [0.0, *TIMES]]
    if mode != "long":
        if b:
            common.extend(x["error"] for x in b if x["final"] and x["k"] == n // 2 - 1)
        assert max(common) == s["common"]
    assert all(len(str(x["ranks"]).split()) == n - 1 for x in rows if not x["det"])
    if strict:
        assert s["status"] == "complete" and s["passed"] == "True" and s["forces"] > 0, (
            path,
            s["status"],
            s["peak"],
        )
    if s["status"] == "complete":
        assert set(TIMES) <= {x["t"] for x in a}
        assert s["until"] == s["reached"]
        if mode in ("long", "stress"):
            assert not b
        else:
            assert s["layers"] == len(TIMES) and len(calls) == 1 + n // 2 * len(TIMES)
            layers = read(path, "layers.csv")
            assert [x["t"] for x in layers] == TIMES
            assert max(x["error"] for x in b) == s["b_peak"] and b[-1]["error"] == s["b_final"]
            for r in layers:
                t = r["t"]
                part = [x for x in b if x["t"] == t]
                assert [x["k"] for x in part if x["final"]] == list(range(n // 2))
                assert (
                    r["peak"] == max(x["error"] for x in part) and r["final"] == part[-1]["error"]
                )
                assert abs(r["standalone_s"] - r["spin_s"] - r["layer_s"]) < 1.0e-9
                assert r["steps"] == sum(x["idx"] > 0 and not x["det"] for x in part)
                for j in range(n // 2):
                    batch = [x for x in part if x["k"] == j]
                    assert batch[0]["u"] == 0.0 and batch[-1]["final"] == 1
                    stop = s["half_mix"] if t == TC else -0.5 * math.log(abs(2 * math.exp(-t) - 1))
                    assert abs(stop - batch[-1]["u"]) < 1.0e-11
                    assert sum(x["det"] for x in batch) == (t > TC)
                    assert batch[-1]["det"] == (t > TC)
                    assert all(
                        x["u"] < y["u"] or y["det"] and x["u"] == y["u"]
                        for x, y in zip(batch, batch[1:])
                    )
    probes = []
    if n in (5, 7) and mode in ("primary", "refined") and s["status"] == "complete":
        probes = audit_probe(path, n, v, rows, strict)
    return s, probes


def profiles(rootdir=OUT):
    rows = []
    for n in (5, 7):
        runs = read(rootdir, f"profile_{n}_times.csv")
        steps = read(rootdir, f"profile_{n}_steps.csv.gz")
        calls = read(rootdir, f"profile_{n}_calls.csv")
        modes = ["original", "tiled"]
        if n == 5:
            modes += ["midpoint", "rk4"]
        assert len(runs) == 3 * len(modes)
        for mode in modes:
            series = sorted([r for r in runs if r["variant"] == mode], key=lambda r: r["trial"])
            assert [r["trial"] for r in series] == [0, 1, 2]
            for r in series:

                def key(x):
                    return x["trial"] == r["trial"] and x["variant"] == mode

                group = [x for x in steps if key(x)]
                logs = [x for x in calls if key(x)]
                assert r["n"] == n and r["forces"] == sum(x["forces"] for x in logs) > 0
                assert r["accepted"] == len(group) - len(logs)
                assert abs(r["cost"] - sum(x["measured_s"] for x in logs)) < 1.0e-8
                assert max(x["error"] for x in group) == r["peak"]
                assert r["passed"] == str(r["status"] == "complete" and r["peak"] + GUARD < 0.01)
                if r["status"] == "complete":
                    if mode in ("original", "tiled"):
                        assert group[-1]["t"] == (1.2 if n == 5 else 0.2)
                    else:
                        assert [x["k"] for x in group if x["final"]] == [0, 1]
                        assert all(x["u"] == 9.0 for x in group if x["final"])
            vals = [x["cost"] for x in series]
            rows.append(
                dict(
                    n=n,
                    variant=mode,
                    low=min(vals),
                    median=median(vals),
                    high=max(vals),
                    passed=all(r["passed"] == "True" for r in series),
                    peak=max(r["peak"] for r in series),
                    **{
                        k: median(r[k] for r in series)
                        for k in (
                            "solve_s",
                            "source_s",
                            "setup_s",
                            "retract_s",
                            "forces",
                            "iterations",
                            "misses",
                        )
                    },
                )
            )
    write(rootdir / "profile.csv", rows)
    return rows


def audit_halfmix(rootdir=OUT):
    rows = read(rootdir, "halfmix.csv")
    states = read(rootdir, "halfmix_steps.csv.gz")
    calls = read(rootdir, "halfmix_calls.csv.gz")
    assert len(rows) == 20 and len(calls) == 24
    assert all(r["error"] + r["delta"] < 0.01 for r in states)
    assert all(r["status"] == "complete" and r["forces"] > 0 for r in calls)
    assert len(states) == len(calls) + sum(r["accepted"] for r in calls)
    for n, v in [(5, 0.0), (5, 0.5), (7, 0.0), (7, 0.5)]:
        primary = read(rootdir / f"primary_candidate_{n}_{v:g}_0", "steps.csv.gz")

        def select(records, limit):
            return [x for x in records if x["n"] == n and x["V"] == v and x["limit"] == limit]

        a = select(states, 0.0)
        assert a[0]["t"] == 0 and a[-1]["t"] == TC
        for limit in (9.0, 11.0):
            out = select(rows, limit)
            assert [r["k"] for r in out] == list(range(n // 2))
            for r in out:
                trace = [x for x in select(states, limit) if x["k"] == r["k"]]
                assert trace[0]["u"] == 0 and trace[-1]["u"] == limit and trace[-1]["final"]
                assert trace[-1]["error"] == r["error"]
                assert r["change"] < 0.000001
                if limit == 9.0:
                    other = next(
                        x for x in primary if x["t"] == TC and x["k"] == r["k"] and x["final"]
                    )
                    assert abs(r["error"] - other["error"]) < 1.0e-10


def audit_pairs(rootdir=OUT):
    rows = read(rootdir, "pair_check.csv")
    traces = read(rootdir, "pair_check_steps.csv.gz")
    stages = read(rootdir, "pair_preparations.csv.gz")
    keys = {(n, v, t) for n in (5, 7) for v in (0.0, 0.5) for t in (0.001, TC)}
    assert len(rows) == len(keys) == 8 and {(r["n"], r["V"], r["t"]) for r in rows} == keys
    expected_stages = expected_traces = 0
    for r in rows:
        n, v, t = int(r["n"]), r["V"], r["t"]
        folder = rootdir / f"primary_candidate_{n}_{v:g}_0"
        assert r["left_hash"] == r["right_hash"] and len(r["left_hash"]) == 64
        assert min(r["left_s"], r["right_s"], r["add_s"]) > 0.0
        assert r["forces"] > 0 and r["backend"] == "orbit"

        def matches(x):
            return x["n"] == n and x["V"] == v and x.get("probe", x["t"]) == t

        original = [
            x
            for x in read(folder, "steps.csv.gz")
            if (x["phase"] == "A" and x["t"] <= t) or (x["phase"] == "B" and x["t"] == t)
        ]
        for side in ("left", "right"):
            path = [x for x in stages if matches(x) and x["side"] == side]
            assert len(path) == r["prep_rows"] == len(original)
            expected_stages += len(path)
            for x, y in zip(path, original):
                assert all(x[k] == y[k] for k in ("t", "phase", "idx", "k", "u", "bond", "final"))
                assert abs(x["error"] - y["error"]) < 1.0e-10
            assert abs(max(x["pair_error"] for x in path) + 2 * GUARD - r["prep_upper"]) < 1.0e-10
        joined = [x for x in traces if matches(x)]
        expected_traces += len(joined)
        primary = [
            x
            for x in read(folder, "probe_steps.csv.gz")
            if x["t"] == t and x["trial"] == 0 and x["mode"] == "own" and x["method"] == "candidate"
        ]
        assert [x["u"] for x in joined] == [x["u"] for x in primary]
        assert max(abs(x["error"] - y["error"]) for x, y in zip(joined, primary)) < 1.0e-10
        assert r["peak"] == max(x["error"] for x in joined)
        assert r["final"] == joined[-1]["error"] and joined[-1]["u"] == 0.125
        assert r["passed"] == "True" and r["peak"] + 2 * GUARD < 0.01 and r["prep_upper"] < 0.01
    assert len(stages) == expected_stages and len(traces) == expected_traces


def audit(rootdir=OUT, strict=True):
    runs = []
    probes = []
    replays = []
    policy = None
    sources = {}
    for args in grid():
        n, v, mode = int(args[0]), float(args[1]), args[3]
        for trial in range(3) if mode == "large" else [0]:
            path = rootdir / f"{mode}_candidate_{n}_{v:g}_{trial}"
            s, pr = audit_case(path, n, v, mode, strict and mode in ("primary", "large"))
            runs.append(s)
            probes.extend(dict(setting=mode, **r) for r in pr)
            files = json.loads((path / "sources.json").read_text())
            assert set(files) == {"adaptive.py", "orbit.py", "site.py", "tiles.py", "defect.py"}
            for name, digest in files.items():
                sources.setdefault(name, set()).add(digest)
            this = json.loads((path / "policy.json").read_text())
            if policy is None:
                policy = this
            if mode == "refined":
                assert this == {**policy, "opening": 0.0005, "join": 0.0005}
            else:
                assert policy == this
            if mode == "large":
                other = rootdir / f"large_frozen_{n}_0_{trial}"
                (fr,) = read(other, "summary.csv")
                trace = read(other, "steps.csv.gz")
                assert fr["n"] == n and fr["trial"] == trial
                assert max(r["error"] for r in trace) == fr["peak"]
                assert fr["peak"] + GUARD < 0.01
                assert [r["t"] for r in read(other, "layers.csv")] == TIMES
                replays.extend([dict(algorithm="frozen", **fr), dict(algorithm="adaptive", **s)])
    for name, digests in sources.items():
        src = OUT.parent.parent / "compact_siip" / name
        assert digests <= {frozen_hash(src), hashlib.sha256(src.read_bytes()).hexdigest()}, (
            name,
            digests,
        )
    write(rootdir / "summary.csv", runs)
    if probes:
        write(rootdir / "bridges.csv", probes)
    write(rootdir / "replays.csv", replays)
    print(
        "Checked",
        len(runs),
        "spatial runs,",
        len(probes),
        "probe rows,",
        len(replays),
        "replay rows",
    )
    for n in (17, 33, 65):
        for method in ("frozen", "adaptive"):
            vals = [x["total_s"] for x in replays if x["algorithm"] == method and x["n"] == n]
            print(n, method, min(vals), median(vals), max(vals))
    profiles(rootdir)
    audit_pairs(rootdir)
    audit_halfmix(rootdir)
    return runs, probes, replays


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--allow-failures", action="store_true")
    args = p.parse_args()
    audit(OUT, not args.allow_failures)
