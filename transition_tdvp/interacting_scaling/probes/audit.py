"""Regrade every archive, verify matched preparations and reconstruct summary tables."""

import csv, hashlib, io, sys, json
from pathlib import Path
import numpy as np
from .observe import (
    HERE,
    BRIDGE,
    CLOCKS,
    VSET,
    GUARD,
    BUDGET,
    OBS,
    model,
    widths,
    totals,
    load,
    file,
    bridge,
)
from . import isolated, prepare, controls


def close(x, y, tol=1e-11):
    assert abs(x - y) < tol, (x, y)


def check_geom(q):
    close(q["ci"] - q["co"], q["loss"], 1e-9)
    assert q["loss"] >= -1e-10 and q["excluded"] == (q["opt"] > 0.02)
    assert q["opt"] <= np.sqrt(-2 * np.expm1(-max(q["loss"], 0) / 2)) + 3e-7


def check_update(q, margin):
    assert (
        q["status"] == "complete" and 0 < q["seconds"] < BUDGET and q["cpu"] > 0 and q["rss"] < 2048
    )
    assert q["bytes"] > 0 and q["rank"] >= 1
    if q["arm"] == "lift":
        assert q["defect"] < 1e-8 and q["w"] <= 6 and q["r"] <= 8
    if q["arm"] == "disabled":
        assert q["backend"] != "orbit"
    if q["arm"] == "trial":
        first = q["trial"]
        assert q["redo"] == (
            q["mag"] > 0.06 or first["max_res"] > 0.0021 or first["compression"] > 0.0004
        )
    if "trace" in q:
        tr = q["trace"]
        assert tr[0][0] == 0 and tr[-1][0] == bridge.S
        assert all(p[0] < r[0] for p, r in zip(tr, tr[1:]))
        close(q["peak"], max(p[1] for p in tr) + margin, 1e-10)
    assert q["pass"] == (q["peak"] < 0.01)


def emit(name, rows, write):
    text = io.StringIO()
    table = csv.DictWriter(text, fieldnames=rows[0].keys(), lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    if write:
        (HERE / name).write_text(text.getvalue())
    else:
        assert (HERE / name).read_text() == text.getvalue()


def audit(write=False):
    if not __debug__:
        raise ValueError("enable assertions")
    for line in (HERE / "trial.sha256").read_text().splitlines():
        h, p = line.split()
        assert hashlib.sha256((HERE / Path(p).name).read_bytes()).hexdigest() == h
    labels = [f"bath-{n}-{v}" for n in [5, 7, 9] for v in VSET]
    labels += [z[0] for jobs in (isolated.jobs, prepare.jobs, controls.jobs) for z in jobs()]
    labels.append("confirm")
    assert set((HERE / "logs").glob("*.json.gz")) == {file(l) for l in labels}
    logs = {l: load(file(l)) for l in labels}
    for l, r in logs.items():
        assert r["label"] == l and 0 < r["rss"] < 2048 and r.get("observer", 0) < OBS
    with (HERE.parents[1] / "dynamical_markov/transition_data/points.csv").open() as f:
        old = {
            (int(z["n"]), float(z["V"]), float(z["time"])): float(z["cmi"])
            for z in csv.DictReader(f)
            if int(z["bath"]) == 1
        }
    bath = []
    attempts = []
    own = []
    for n in (5, 7, 9):
        for v in VSET:
            b = logs[f"bath-{n}-{v}"]
            assert [r["t"] for r in b["rows"]] == CLOCKS and sum(
                r["observer"] for r in b["rows"]
            ) < OBS
            for w in widths(n):
                assert b["widths"][str(w)] == totals(
                    [q for r in b["rows"] for op in r["rows"] for q in op["geom"] if q["w"] == w]
                )
            for r in b["rows"]:
                assert [o["j"] for o in r["rows"]] == list(range(0, n - 1, 2))
                t = r["t"]
                if v in (0.5, 0.0):
                    close(old[n, v, t], r["cmi"], 1e-9)
                for o in r["rows"]:
                    if t == model.TC:
                        assert o["p"] == 0.5
                    assert [q["w"] for q in o["geom"]] == widths(n)
                    for q in o["geom"]:
                        check_geom(q)
                        bath.append(dict(n=n, V=v, t=t, cmi=r["cmi"], j=o["j"], p=o["p"], **q))
    for n in (7, 9):
        for v in (0.5, 1.4):
            pos = logs[f"place-{n}-{v}"]
            for q in pos["rows"]:
                (ref,) = [
                    r
                    for r in bath
                    if r["n"] == n
                    and r["V"] == v
                    and r["t"] == model.TC
                    and q["w"] == r["w"]
                    and q["j"] == r["j"]
                ]
                close(q["errors"][q["starts"].index(ref["left"])], ref["opt"], 1e-8)
                assert q["excluded"] == (min(q["errors"]) > 0.02)
    original = isolated.cases()
    for i, (n, v, t) in enumerate(original):
        row = logs[f"inside-{i}"]
        assert (n, v, t) == (row["n"], row["v"], row["t"]) and row["gap"] < 1e-9
        assert (row["geom"][0]["loss"] >= 0.1) == (i < 14)
        for q in row["geom"]:
            check_geom(q)
        for a in row["methods"]:
            if a["arm"] == "lift":
                assert a["pre"] + 1e-8 >= a["chosen"]["opt"] and not a["pass"]
            else:
                assert a["backend"] == "midpoint" and a["pass"]
    for i in range(14):
        r = logs[f"trial-{i}-0"]
        assert r["digest"] == logs[f"inside-{i}"]["digest"]
        assert r["methods"][-1]["pass"] and r["methods"][-1]["backend"] == "midpoint"
    ratios = []
    for i in range(3):
        for label, pair in [(f"trial-6-{i}", "trial"), (f"repeat-{i}", "relaxed")]:
            r = logs[label]
            assert r["digest"] == logs["inside-6"]["digest"]
            a, b = r["methods"][:: (-1 if i % 2 else 1)]
            assert (a["arm"], b["arm"]) == ("ranked", pair) and a["pass"] and b["pass"]
            if pair == "trial":
                ratios.append(a["seconds"] / b["seconds"])
    for n in (5, 7):
        for i, t in enumerate(BRIDGE):
            r = logs[f"join-{n}-{i}"]
            assert r["total"] == 2 * n and r["t"] == t and r["radius"] < 1e-10
            for q in r["geom"]:
                check_geom(q)
                if t == model.TC:
                    close(q["loss"], bridge.ENT, 1e-9)
                    close(q["opt"], np.sqrt(2 - 2 * bridge.WEIGHTS[0]), 1e-9)
            assert r["methods"][1]["backend"] == "orbit"
            if n == 5 and t == model.TC:
                assert r["methods"][2]["backend"] == "midpoint" and r["methods"][2]["pass"]
    for label in ("scramble", "exterior"):
        a = logs[label + "-0"]
        for d in [1, 8] if label == "scramble" else [8]:
            b = logs[f"{label}-{d}"]
            assert b["gap"] < 1e-10
            close(a["geom"][0]["loss"], b["geom"][0]["loss"], 1e-9)
            close(a["geom"][0]["optimum"], b["geom"][0]["optimum"], 1e-7)
            np.testing.assert_allclose(a["spec"], b["spec"], atol=1e-9, rtol=0)
            if label == "exterior":
                assert b["rank"] > a["rank"] and b["window"] < 1e-9 and b["iso"] < 1e-10
                assert all(q["pass"] for q in a["methods"] + b["methods"])
    for l, r in logs.items():
        for a in r.get("methods", []):
            margin = 2 * (GUARD + r["radius"]) if l.startswith("join-") else GUARD
            check_update(a, margin)
            attempts.append(
                dict(
                    job=l,
                    n=r.get("total", r["n"]),
                    arm=a["arm"],
                    backend=a["backend"],
                    peak=a["peak"],
                    passed=a["pass"],
                    seconds=a["seconds"],
                    cpu=a["cpu"],
                    rss=a["rss"],
                    bond=a["rank"],
                    work=a["work_rank"],
                    bytes=a["bytes"],
                    fit=a.get("r"),
                    width=a.get("w"),
                    pre=a.get("pre"),
                    forces=a.get("forces"),
                    matvecs=a.get("matvecs"),
                    residual=a.get("relative_defect"),
                )
            )
        if "reports" not in r:
            continue
        join = r["bridge"]
        copies = 1 + int(join)
        assert len(r["reports"]) == copies
        seq = r["reports"][0]["rows"]
        for report in r["reports"]:
            assert (
                report["status"] == "complete"
                and 0 < report["observer"] < OBS
                and 0 < report["cost"] < BUDGET
            )
            assert seq == report["rows"] and all(q.get("defect", 0) < 1e-8 for q in report["rows"])
        assert [q["t"] for q in r["checks"]] == (list(BRIDGE) if join else [0.85])
        for q in r["checks"]:
            a = q["update"]
            check_update(a, copies * GUARD)
            close(q["cost"], q["prep"] + a["seconds"])
            assert q["cost"] <= BUDGET
            errors = [
                max(x["pair_error"] + 2 * GUARD if join else 0, x["error"] + GUARD)
                for x in seq
                if (x["stage"] in ("split", "clock") and x["t"] <= q["t"]) or x["t"] == q["t"]
            ]
            close(q["prep_peak"], max(errors))
            close(q["peak"], max(max(errors), a["peak"]))
            assert q["passed"] == (q["peak"] < 0.01) == (q["first_miss"] is None)
            own.append(
                dict(
                    job=l,
                    n=r["total"],
                    t=q["t"],
                    backend=a["backend"],
                    peak=q["peak"],
                    prep_peak=q["prep_peak"],
                    first=q["first_miss"],
                    first_time=q["first_time"],
                    passed=q["passed"],
                    total=q["cost"],
                    prep=q["prep"],
                    marginal=a["seconds"],
                    cpu=q["cpu"],
                    rss=r["rss"],
                )
            )
    assert (
        logs["confirm"]["checks"][0]["input"] == logs["own-center-7-ranked"]["checks"][0]["input"]
    )
    for name, rows in [("baths.csv", bath), ("isolated.csv", attempts), ("prepared.csv", own)]:
        emit(name, rows, write)
    print(
        "probes",
        len(logs),
        "jobs",
        len(attempts),
        "isolated attempts",
        len(own),
        "prepared branches",
        len(bath),
        "bath windows",
        np.median(ratios),
        min(ratios),
        max(ratios),
    )


if __name__ == "__main__":
    audit("--write" in sys.argv)
