"""Replay schedules and reconstruct all physical diagnostics from the first logs."""

import csv, gzip, io, json, sys
import numpy as np
from .measure import HERE, RAW, TIMES, EXPOSURE, WIDTHS
from .direct import grid, schedule, initialize
from .bound import stats


def load(name):
    with gzip.open(RAW / (name + ".json.gz")) as src:
        a = json.load(src)
    assert (
        a["status"] == "complete"
        and 0 < a["cpu"]
        and 0 < a["rss"] < 2048
        and 0 < a["seconds"] < 420
    )
    return a


def schedule_check(a, case):
    n, v = a["n"], a["v"]
    screened = case not in ("bare", "control")
    clocks = (
        TIMES[:4]
        if case == "control"
        else TIMES + ([3.0] if n <= 7 and case in ("screen", "bare") else [])
    )
    step = 0.0025 if case == "control" else 0.025
    assert a.get("clocks", clocks) == clocks and a.get("h", step) == step
    if case == "sample":
        for kind, times, p in [
            ("step", list(grid(clocks, step)), None),
            ("finite", [(x, None, None) for x in clocks], EXPOSURE),
        ]:
            measurements = [q for q in a["seq"] if q["kind"] == kind]
            assert len(measurements) == len(times)
            for q, (t, h, _) in zip(measurements, times):
                assert (
                    q["j"] == n // 2 - 1
                    and q["time"] == t
                    and abs(q["p"] + 0.5 * np.expm1(-2 * (p or 0.15 * h))) < 1e-14
                )
        return
    assert [q["time"] for q in a["finite"]] == clocks
    k = 0
    for t, h, c in [(0.0, 0.0, False), *grid(clocks, step)]:
        ops = (
            schedule(n, v, h, screened) if t else ([] if case == "TT" else initialize(n, screened))
        )
        for i, op in enumerate(ops):
            if op.kind not in ("mix", "xnoise", "znoise"):
                continue
            q = a["seq"][k]
            k += 1
            assert (q["time"], q["dt"], q["i"], q["kind"], q["j"], q["p"]) == (
                t,
                h,
                i,
                op.kind,
                op.j,
                op.arg,
            )
    assert k == len(a["seq"])


def describe(x):
    v = np.maximum(0.0, np.array(x))
    return [max(v), sum(v), sum(np.sqrt(v))]


def direct(a):
    n, v, c = a["n"], a["v"], a["case"]
    schedule_check(a, c)
    rows, probes = [], []
    for q in a["finite"]:
        t = q["time"]
        assert (
            q["j"] == n // 2 - 1
            and q["exposure"] == EXPOSURE
            and q["probability"] == -0.5 * np.expm1(-2 * EXPOSURE)
        )
        seq = [r for r in a["seq"] if r["time"] <= t]
        for w in map(str, [w for w in WIDTHS if w < n]):
            x = [r["L"][w] for r in seq]
            assert min(x) > -1e-10 and q["L"][w] > -1e-10 and q["opt"][w] >= 0
            first = next((r["time"] for r in seq if r["L"][w] > 1e-4), None)
            rows.append(
                [
                    c,
                    n,
                    v,
                    t,
                    w,
                    len(x),
                    *describe(x),
                    first,
                    q["vacuum"],
                    q["uncoupled"],
                    q["purity"],
                ]
            )
            probes.append(
                [
                    c,
                    n,
                    v,
                    t,
                    w,
                    q["j"],
                    q["exposure"],
                    q["probability"],
                    max(0, q["L"][w]),
                    q["opt"][w],
                    q["motion"],
                ]
            )
    if c == "control":
        assert len(a["seq"]) == 606
        mx, total, sq = describe([r["L"]["4"] for r in a["seq"]])
        goal = (0.00003538, 0.002233, 0.7233) if v == 0.45 else (0.00007639, 0.005129, 1.2481)
        assert all(
            abs(u - g) < b for u, g, b in zip((mx, total, sq), goal, (5.2e-9, 5.2e-7, 5.2e-5))
        )
    return rows, probes


def tt(a):
    schedule_check(a, "TT")
    score = stats(a)
    assert score["residual"] >= 0 and score["err"] >= 0 and 0 < a["bond"] <= a["rank"]
    rows = []
    for w in "468":
        bounds = score[w]
        assert all(
            0 <= bounds[k + "_lower"] <= bounds[k + "_upper"] for k in ("max", "sum", "sqrt")
        )
        rows.append(
            [
                a["n"],
                a["v"],
                a["rank"],
                w,
                len(a["seq"]) + a["n"],
                score["residual"],
                score["err"],
                *bounds.values(),
                bounds["max_upper"] <= 1e-4,
            ]
        )
    return rows


def cross(a, b):
    data = a["seq"]
    assert len(data) + b["n"] == len(b["seq"])
    ratio = 0.0
    for q, ref in zip(data, b["seq"][b["n"] :]):
        for w in "468":
            z = ref["ds"] - ref["L"][w]
            centre, r, rem = q["g"][w]
            ratio = max(ratio, abs(centre - z) / (r + rem))
            assert centre - r - 1e-11 <= z <= centre + r + rem + 1e-11
    for w in "468":
        f = stats(a)[w]
        for k, val in zip(("max", "sum", "sqrt"), describe([r["L"][w] for r in b["seq"]])):
            assert f[k + "_lower"] <= val + 1e-8 and val <= f[k + "_upper"] + 1e-8
    return ratio


def samples(a):
    schedule_check(a, "sample")
    rows = []
    for k in ["step", "finite"]:
        seq = [q for q in a["seq"] if q["kind"] == k]
        for w in "46":
            x, y, z = np.array([q["g"][w] for q in seq]).T
            b, c, d = np.array([q["g"]["8"] for q in seq]).T
            lower = np.maximum(0, b - c - (x + y + z))
            rows.append(
                [
                    a["n"],
                    a["v"],
                    a["rank"],
                    k,
                    w,
                    len(seq),
                    max(q["err"] for q in seq),
                    max(b - x),
                    max(y + c + z),
                    *describe(lower),
                ]
            )
    return rows


def audit(write=False, blind=True):
    assert __debug__
    D, P, T, S, J = [], [], [], [], []

    def read(k):
        a = load(k)
        J.append(
            [k, a["n"], a["v"], len(a["seq"]), a["seconds"], a["cpu"], a["rss"], a.get("bond", "")]
        )
        return a

    baseline = [
        f"{g}-{n}-{v:g}" for n in [5, 7, 9] for v in [0, 0.5, 1.4] for g in ["bare", "screen"]
    ]
    for k in ["control-7-0.45", "control-7-1.4", *baseline] + (["blind-7-0.83"] if blind else []):
        a = read(k)
        assert k == f"{a['case']}-{a['n']}-{a['v']:g}"
        d, p = direct(a)
        D += d
        P += p
    for n, v, r in [(9, 0.5, 48), (13, 0.5, 112), (17, 0.5, 112), (13, 1.4, 80), (17, 1.4, 80)]:
        a = read(f"TT-{n}-{v:g}-{r}-8")
        assert (a["n"], a["v"], a["rank"], a["tol"], a["width"]) == (n, v, r, 1e-11, 8)
        T += tt(a)
        if n == 9:
            print("Direct vs TT gain discrepancy over radius", cross(a, load("screen-9-0.5")))
        if n == 17 and v == 0.5:
            assert stats(a)["6"]["max_upper"] < 1e-4
    for n in [13, 17, 25, 33, 65]:
        for v in [0, 0.5, 1.4]:
            a = read(f"sample-{n}-{v:g}-20")
            assert (a["n"], a["v"], a["rank"]) == (n, v, 20)
            S += samples(a)
    assert sorted(j[0] + ".json.gz" for j in J) == sorted(f.name for f in RAW.glob("*.json.gz"))

    def export(name, head, rows):
        stream = io.StringIO()
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(head.split())
        w.writerows(rows)
        f = HERE / (name + ".csv")
        if write:
            f.write_text(stream.getvalue())
        else:
            assert f.read_text() == stream.getvalue(), name

    export(
        "direct", "case n V T width calls peak total sqrt_sum first_miss vacuum uncoupled purity", D
    )
    export("probes", "case n V T width site exposure p loss optimum motion", P)
    export(
        "bounds",
        "n V cap width calls budget uncertainty max_lo max_hi sum_lo sum_hi sqrt_lo sqrt_hi small",
        T,
    )
    export(
        "samples",
        "n V cap kind width calls max_tail peak_gap max_uncertainty lower_peak lower_sum lower_sqrt",
        S,
    )
    export("jobs", "file n V recorded_calls wall_s cpu_s rss_mib bond", J)
    print("Physical diagnostics checked", len(J), "runs", sum(j[3] for j in J), "calls")


if __name__ == "__main__":
    audit("--write" in sys.argv, "--blind" in sys.argv or (RAW / "blind-7-0.83.json.gz").exists())
