"""Validate logged endpoints and prefixes, summarize losses and matched costs."""

import csv
from collections import defaultdict
import gzip

import numpy as np
from .lift_run import OUT, TIMES, TC, tasks, save, endpoint_path

KEY = ("n", "V", "w", "r", "cap", "dt")
GUARD = 2.0e-6
GROUPS = ("primary", "controls", "refine", "halo", "nine", "scale", "late", "long_scale")


def read(path):
    records = defaultdict(list)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as stream:
        for x in csv.DictReader(stream):
            y = {k: v if k in ("phase", "kind") else float(v) for k, v in x.items() if v}
            assert all(np.isfinite(v) for v in y.values() if not isinstance(v, str))
            records[tuple(y[k] for k in KEY + ("trial",))].append(y)
    return records


def validate(g):
    detailed = g not in ("scale", "long_scale", "repeat")
    endpoints = read(endpoint_path(OUT, g))
    gates = read(OUT / f"{g}_gates.csv.gz") if detailed else {}
    cases = list(tasks(g))
    assert len(cases) == len(endpoints)
    for args, kwargs in cases:
        n, V, w, r, cap, dt = args[:6]
        key = args if len(args) == 7 else args + (0,)
        rows = endpoints[key]
        late = kwargs.get("late", False)
        a = [x for x in rows if x["phase"] == "A"]
        b = [x for x in rows if x["phase"] == "B"]
        assert set(TIMES) <= {x["t"] for x in b}
        assert {x["t"] for x in b} == {x["t"] for x in a if x["anchor"] and x["t"] <= 1.2}
        assert len(a) + len(b) == len(rows)
        assert a[-1]["t"] == (8.0 if late else 1.2) and b[-1]["t"] == 1.2
        if late:
            assert np.log((n - 1) // 2) / 0.6 in {x["t"] for x in a}
        assert all(x["step"] == i for i, x in enumerate(a))
        assert all(0 < y["t"] - x["t"] <= dt + 1.0e-12 for x, y in zip(a, a[1:]))
        assert all(x["t"] < y["t"] for x, y in zip(b, b[1:]))
        assert a[0]["error"] == 0 and b[0]["error"] == 0
        assert all(
            x["amortized_s"] >= x["standalone_s"] - 1.0e-8
            and x["max_unitary_defect"] < 1.0e-9
            and x["max_bond"] <= cap
            and x["norm_drift"] < 1.0e-10
            and x["depth"] <= x["gates"]
            and x["max_width"] <= w
            and x["max_fit"] <= r
            for x in rows
        )
        assert all(
            abs(x["standalone_s"] - a[int(x["step"])]["standalone_s"] - x["bath_s"]) < 1.0e-8
            for x in b
        )
        assert (
            abs(rows[-1]["amortized_s"] - sum(x["bath_s"] for x in b) - a[-1]["standalone_s"])
            < 1.0e-8
        )
        if not detailed:
            continue
        records = defaultdict(list)
        for x in gates[key]:
            records[x["phase"], x["step"]].append(x)
        m = (n - 1) // 2
        for x in rows:
            seq = records.pop((x["phase"], x["step"]), [])
            count = (
                2 * (m + (m - 1 if V else 0)) + 2 * (n - 1)
                if x["phase"] == "A"
                else m * (1 + int(x["t"] > TC))
            )
            assert len(seq) == (count if x["t"] else 0)
            assert all(u["i"] == j and u["t"] == x["t"] for j, u in enumerate(seq))
            assert x["prefix_peak"] == max((u["error"] for u in seq), default=0.0)
            mix = [u for u in seq if u["kind"] == "mix"]
            expected = n - 1 if x["phase"] == "A" else m
            assert len(mix) == (expected if x["t"] else 0)
            assert all(-1.0e-10 < u["loss"] < 0.694 and u["local"] <= 2 for u in mix)
        assert not records
    if detailed:
        assert set(endpoints) == set(gates)
    return endpoints, gates


def select(rows, phase):
    if phase == "both":
        return [x for x in rows if x["t"] <= 1.2]
    if phase == "B":
        return [x for x in rows if x["phase"] == "B"]
    limit = {"A": 1.2, "A1": 1.0, "A8": 8.0}[phase]
    return [x for x in rows if x["phase"] == "A" and x["t"] <= limit]


def summarize(head, rows, phase, repeated):
    data = select(rows, phase)
    end = data[-1]
    cost = "amortized_s" if phase in ("both", "B") else "standalone_s"
    times = []
    for trial in repeated or [rows]:
        chosen = select(trial, phase)
        assert len(chosen) == len(data)
        assert all(
            x["t"] == y["t"] and abs(x["error"] - y["error"]) < 1.0e-8 for x, y in zip(chosen, data)
        )
        times.append(chosen[-1][cost])

    def worst(x):
        return max(x["error"], x.get("prefix_peak", 0.0))

    peak = max(data, key=worst)
    first = next((x for x in data if worst(x) + GUARD >= 0.01), None)
    result = dict(
        **head,
        phase=phase,
        peak=worst(peak),
        peak_t=peak["t"],
        peak_layer=peak["phase"],
        common_peak=max(x["error"] for x in data if x["t"] in TIMES),
        endpoint_peak=max(x["error"] for x in data),
        final=end["error"],
        prefix_peak=max((x["prefix_peak"] for x in data if "prefix_peak" in x), default=None),
        first_fail_t=first["t"] if first else None,
        success=bool(first is None and "prefix_peak" in peak),
        standalone_s=end["standalone_s"],
        amortized_s=end[cost],
        med_s=np.median(times),
        lo_s=min(times),
        hi_s=max(times),
        repeats=len(times),
    )
    for k in (
        "split",
        "norm_drift",
        "hermiticity",
        "negative",
        "rss_mib",
        "depth",
        "gates",
        "fits",
        "max_width",
        "max_fit",
        "discard",
        "max_bond",
        "work_bond",
        "max_unitary_defect",
    ):
        result[k] = max((x[k] for x in data if k in x), default=None)
    return result


def losses(head, seq):
    for phase in ("A", "B"):
        subset = [x for x in seq if x["kind"] == "mix" and x["phase"] == phase]
        peak = max(subset, key=lambda x: x["loss"])
        v = [x["loss"] for x in subset]
        yield dict(
            **head,
            phase=phase,
            count=len(v),
            median=np.median(v),
            p95=np.quantile(v, 0.95),
            max_loss=max(v),
            worst_t=peak["t"],
            worst_j=int(peak["j"]),
            worst_gate=peak["local"],
            worst_fit_residual=peak["fit_residual"],
            max_gate=max(x["local"] for x in subset),
        )


def audit():
    repeats = defaultdict(list)
    for key, data in validate("repeat")[0].items():
        repeats[key[:-1]].append(data)
    summary, events, cones = [], [], []
    for group in GROUPS:
        endpoints, gates = validate(group)
        print(
            group,
            len(endpoints),
            "runs",
            sum(map(len, endpoints.values())),
            "endpoints",
            sum(map(len, gates.values())),
            "prefixes",
        )
        for key, rows in endpoints.items():
            n, V, w, r, cap, dt, _ = key
            head = dict(group=group, n=int(n), V=V, w=int(w), r=int(r), cap=int(cap), dt=dt)
            for phase in ["A8"] if group in ("late", "long_scale") else ["A", "A1", "B", "both"]:
                timings = repeats.get(key[:-1], []) if phase != "A8" else []
                assert len(timings) in (0, 3)
                summary.append(summarize(head, rows, phase, timings))
            if key in gates:
                events.extend(losses(head, gates[key]))
            critical = next(x for x in rows if x["phase"] == "B" and x["t"] == TC)
            assert abs(critical["corr"] - 1) < 1.0e-9
            cones.append(
                dict(
                    **head,
                    min_depth=int(np.ceil((n - 1) / (2 * (w - 1)))),
                    depth=int(critical["depth"]),
                    gates=int(critical["gates"]),
                    discard=critical["discard"],
                    error=critical["error"],
                )
            )
    assert all(x["success"] for x in summary if x["group"] in ("refine", "nine"))
    assert all(
        not x["success"] and x["peak"] > 0.01
        for x in summary
        if x["group"] in ("scale", "long_scale")
    )
    save(OUT / "summary.csv", summary)
    save(OUT / "losses.csv", events)
    save(OUT / "cones.csv", cones)


if __name__ == "__main__":
    audit()
