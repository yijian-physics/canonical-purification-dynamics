"""Recompute cut bounds, endpoint coverage and failure metrics from new tables."""

import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("diagnostics")
TC = np.log(2.0)
TIMES = sorted(
    [0.001, 0.01, 0.2, 1.0, 1.2, TC] + [TC + d for d in (-0.1, -0.01, -0.001, 0.001, 0.01, 0.1)]
)


def read(name):
    path = OUT / name
    with (gzip.open if name.endswith(".gz") else open)(path, "rt") as stream:
        for row in csv.DictReader(stream):
            for k, v in row.items():
                if k != "method" and v:
                    row[k] = float(v)
                    assert math.isfinite(row[k])
            yield row


def check_probes():
    rows = list(read("residual.csv"))
    jac = list(read("jacobi.csv"))
    assert len(rows) == 58 and len(jac) == 60
    for r in rows + jac:
        assert abs(r["full"] - r["full_abs"] / max(1.0e-12, r["rhs"])) < 1.0e-12
        assert abs(r["local"] - r["local_abs"] / max(1.0e-12, r["projected_rhs"])) < 1.0e-12
        assert r["local_abs"] <= r["full_abs"] + 1.0e-10
        assert abs(np.hypot(r["retained"], r["missing"]) - r["local_abs"]) < 1.0e-10
    for n in (5, 7):
        sample = [r for r in rows if r["n"] == n]
        assert len([r for r in sample if r["method"] == "site"]) == 17
        for cap in (4, 8, 16):
            assert sum(r["method"] == "coupled" and r["cap"] == cap for r in sample) == 4
    expected = {
        (n, t, j, floor)
        for n in (5, 7)
        for t in (0.001, 0.01, 0.2, TC, 1.2)
        for j in range(3)
        for floor in (0.0, 0.01)
    }
    assert {(r["n"], r["t"], r["trial"], r["floor"]) for r in jac} == expected
    for k in ("site", "coupled"):
        selected = [r for r in rows if r["method"] == k]
        large = [r for r in selected if r["full"] > 0.01]
        print(
            k,
            len(large),
            "large defects,",
            sum(r["local"] <= 0.01 for r in large),
            "two-site misses",
        )
    for floor in (0.0, 0.01):
        selected = [r for r in jac if r["floor"] == floor]
        cost = [sum(r["total_s"] for r in selected if r["trial"] == i) for i in range(3)]
        print("floor", floor, "median per 10 solves", float(np.median(cost)))


def audit():
    check_probes()
    cuts = defaultdict(list)
    for r in read("cuts.csv.gz"):
        entries = cuts[int(r["n"]), r["t"], int(r["cut"])]
        assert r["index"] == len(entries) + 1 and r["sigma"] >= 0
        entries.append(r["sigma"])
    count = len(cuts)
    capacity = {}
    for r in read("capacity.csv"):
        n, t = int(r["n"]), r["t"]
        assert (n, t) not in capacity
        capacity[n, t] = r
        tails = []
        for k in range(1, n):
            values = np.array(cuts.pop((n, t, k)))
            assert len(values) == 4 ** min(k, n - k) and np.all(np.diff(values) <= 0)
            assert abs(np.linalg.norm(values) - 1.0) < 1.0e-10
            tails.append(np.r_[np.sqrt(np.cumsum(values[::-1] ** 2))[::-1], 0.0])
        assert max(int(np.argmax(y < 0.01)) for y in tails) == r["needed"]
        for key in r:
            if key.startswith("lower"):
                k = int(key[5:])
                bound = max(y[min(k, len(y) - 1)] for y in tails)
                assert abs(bound - r[key]) < 1.0e-12 and bound - 2.0e-12 <= r["tt" + str(k)]
    assert not cuts
    for n in (5, 7, 9):
        assert all((n, t) in capacity for t in TIMES)
    assert [capacity[n, 1.2]["needed"] for n in (7, 9)] == [28, 31]

    def key(row):
        return int(row["n"]), row["method"], int(row["split"])

    groups = defaultdict(list)
    for r in read("endpoints.csv"):
        assert (r["n"], r["t"]) in capacity and r["margin"] == 2.0e-6
        if r["method"] == "site":
            assert abs(r["ambient"] - r["absolute"] / r["rhs"]) < 1.0e-12
            assert r["bond"] == 4
        groups[key(r)].append(r)
    assert set(groups) == {(n, method, 1) for n in (5, 7) for method in ("site", "EXTENDED")} | {
        (5, "site", 8)
    }
    seen = set()
    for r in read("runs.csv"):
        k = key(r)
        assert k not in seen
        seen.add(k)
        records = groups[k]
        ts = [x["t"] for x in records]
        assert all(b > a for a, b in zip(ts, ts[1:]))
        assert r["steps"] + 1 == len(ts) and ts[-1] == r["end"]
        assert {t for t in TIMES if t <= r["end"]} <= set(ts)
        assert r["final"] == records[-1]["error"]
        peak = max(records, key=lambda x: x["error"])
        assert (r["peak_t"], r["peak"]) == (peak["t"], peak["error"])
        first = next((a["t"] for a in records if a["error"] + a["margin"] >= 0.01), "")
        assert first == r["first_fail"]
        assert (first == "") == (k == (5, "EXTENDED", 1))
    assert seen == set(groups)
    coarse = [r for r in groups[5, "site", 1] if r["t"] <= 0.2]
    fine = groups[5, "site", 8]
    assert len(fine) == 8 * (len(coarse) - 1) + 1
    assert all(x["t"] == y["t"] for x, y in zip(coarse, fine[::8]))
    assert coarse[0]["error"] == fine[0]["error"]
    ref = [(0.015154, 0.013649, 0.007460, 0.000856), (0.026547, 0.024696, 0.015816, 0.002349)]
    for c, f, expected in zip(coarse[-2:], fine[::8][-2:], ref):
        cap = capacity[5, c["t"]]
        values = (c["error"], f["error"], cap["tt4"], cap["tt8"])
        assert max(abs(a - b) for a, b in zip(values, expected)) <= 5.1e-7
    assert abs(capacity[5, 0.2]["lower4"] - 0.013116) < 5.0e-7
    assert abs(coarse[-1]["projected"] - 5.38e-5) < 1.0e-8
    assert abs(coarse[-1]["ambient"] - 0.126) < 0.0005
    print(
        sum(map(len, groups.values())),
        "solver snapshots,",
        len(capacity),
        "reference roots,",
        count,
        "Schmidt spectra checked",
    )
    return groups, capacity


if __name__ == "__main__":
    audit()
