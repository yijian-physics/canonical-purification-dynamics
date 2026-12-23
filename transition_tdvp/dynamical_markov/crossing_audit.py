"""Verify the time and exposure clocks, every score and independent residual probes."""

import csv
import gzip
import math

import numpy as np

from .model import TC, TIMES
from .spatial_crossing import GUARD, OUT, RUNS, save

SIZES = (17, 33, 65)


def read(name):
    path = OUT / name
    with (gzip.open if name.endswith("gz") else open)(path, "rt") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            if k not in ("mode", "kind", "passed"):
                row[k] = float(v)
                assert math.isfinite(row[k]), (name, k)
    assert rows
    return rows


def verify(n, mode):
    prefix = f"{mode}_{n}_"
    cfg = RUNS[mode]
    (total,) = read(prefix + "summary.csv")
    steps = read(prefix + "steps.csv.gz")
    table = read(prefix + "times.csv")
    probes = read(prefix + "probe.csv")
    assert all(r["n"] == n for r in [total, *steps, *table, *probes])
    assert all(total[k] == v for k, v in vars(cfg).items())
    assert total["stored"] <= cfg.cap and total["local_dim"] <= 4 * cfg.cap**2
    assert total["a_forces"] == 4 * total["a_steps"]
    assert total["b_forces"] == 4 * total["b_steps"] == total["b_solves"]
    assert total["a_solves"] >= total["a_forces"]
    A = [r for r in steps if r["kind"] == "A"]
    assert len(A) == total["a_steps"] + 1 and A[0]["t"] == cfg.opening
    assert set(TIMES) <= {r["t"] for r in A} and A[-1]["t"] == TIMES[-1]
    assert all(
        0 < s["t"] - r["t"] <= min(cfg.growth * r["t"], cfg.step) + 1.0e-14
        for r, s in zip(A, A[1:])
    )
    assert [r["t"] for r in table] == TIMES
    assert max(r["error"] for r in A) == total["a_peak"]
    assert all(0 <= r["error"] < 0.01 - GUARD for r in steps)
    assert total["passed"] == "True" and total["peak"] == max(r["error"] for r in steps)
    assert total["drift"] == max(r["norm_drift"] for r in steps) < 1.0e-10
    count = len(A)
    billed = 0.0
    for r in table:
        t = r["t"]
        stop = cfg.exposure if t == TC else -0.5 * np.log(abs(2 * np.exp(-t) - 1))
        B = [x for x in steps if x["kind"] == "B" and x["t"] == t]
        count += len(B)
        assert max(x["error"] for x in B) == r["b_peak"]
        assert B[-1]["error"] == r["b_final"]
        assert r["a_error"] == next(x["error"] for x in A if x["t"] == t)
        assert sum(x["det"] for x in B) == (n // 2) * (t > TC)
        assert len(B) - sum(x["det"] for x in B) == r["b_steps"]
        assert [x["k"] for x in B if x["final"]] == list(range(n // 2))
        assert all(x["k"] <= y["k"] for x, y in zip(B, B[1:]))
        for k in range(n // 2):
            group = [x for x in B if x["k"] == k]
            assert group[-1]["final"] == 1 and group[-1]["det"] == (t > TC)
            if t > TC:
                assert group[-2]["u"] == group[-1]["u"]
                group = group[:-1]
            assert group[0]["u"] > 0 and abs(group[-1]["u"] - stop) < 1.0e-12
            assert all(x["u"] < y["u"] for x, y in zip(group, group[1:]))
        billed += r["layer_s"]
        assert abs(r["amortized_s"] - r["a_s"] - billed) < 1e-10
        assert abs(r["standalone_s"] - r["a_s"] - r["layer_s"]) < 1e-10
        local = [x for x in probes if x["t"] == t]
        assert len(local) == 4 and local[0]["k"] == -1
        assert local[0]["ambient"] < 1e-9
        assert all(x["ambient"] < 1e-3 and x["absolute"] < 1e-8 for x in local)
    assert count == len(steps)
    assert sum(r["b_steps"] for r in table) == total["b_steps"]
    assert abs(total["total_s"] - table[-1]["amortized_s"]) < 1.0e-9
    assert abs(total["total_s"] - total["a_s"] - total["b_s"]) < 1.0e-9
    return total, table, len(steps), max(r["ambient"] for r in probes)


def audit():
    repeats = read("timing.csv")
    assert len(repeats) == 12
    rows = []
    for mode in RUNS:
        for n in SIZES:
            s, table, count, worst = verify(n, mode)
            runs = [r for r in repeats if r["mode"] == mode and r["n"] == n]
            assert sorted(x["trial"] for x in runs) == ([] if mode == "refined" else [1, 2])
            for r in runs:
                assert all(
                    r[k] == s[k]
                    for k in ("a_steps", "b_steps", "a_solves", "b_solves", "stored", "local_dim")
                )
                assert r["endpoint_peak"] <= s["peak"] + 1.0e-10
            times = [r["total_s"] for r in [s, *runs]]
            tc = next(x for x in table if x["t"] == TC)
            rows.append(
                dict(
                    mode=mode,
                    n=n,
                    scores=count,
                    a_peak=s["a_peak"],
                    peak=s["peak"],
                    critical=tc["b_final"],
                    critical_layer=tc["b_peak"],
                    at_tc_s=tc["standalone_s"],
                    median_s=np.median(times),
                    lo_s=min(times),
                    hi_s=max(times),
                    rss_mib=s["rss_mib"],
                    bond=s["stored"],
                    max_ambient=worst,
                )
            )
    save(OUT / "comparison.csv", rows)
    stress = read("interaction.csv")
    assert all(max(r["error"] for r in stress if r["prune"] == p) > 0.01 for p in (1.0e-7, 1.0e-11))
    print("Verified", sum(r["scores"] for r in rows), "signed errors across", len(rows), "runs")
    return rows


if __name__ == "__main__":
    audit()
