"""Alternating independent timings, with the cheaper ablation on alternating ends."""

import sys
from statistics import median
from .design import JOBS, SERIAL, ARMS, read, raw, scored
from .economy import OPTS, METHOD, origin
from .run import launch
from .tables import check, write

ORDER = ARMS + ["seed"]


def trials():
    for k in SERIAL:
        for r in range(1, 5):
            for i, s in enumerate(ORDER if r % 2 else ORDER[::-1], 1):
                m, p = (METHOD, OPTS) if s == "seed" else (s, {})
                label = ("seed-timing-" if s == "seed" else "timing-") + k
                yield k, r, s, label, m, p, i if r % 2 else i - 1


def run():
    for k, r, s, label, m, p, i in trials():
        launch(label, JOBS[k], m, p, rep=r, pos=i)


def build():
    end = 0
    points = {}
    observed = {}
    for k, r, s, label, m, p, i in trials():
        x = read(raw(label, m, r))
        assert end < x["start_ns"] and x["position"] == i
        end = x["end_ns"]
        check(x, JOBS[k], m, p)
        ref = origin(k, JOBS[k]) if s == "seed" else k
        base = read(raw(ref, m))
        assert x["stop"] == "complete" and x["entered"] == base["entered"]
        assert [c["output"] for c in x["calls"]] == [c["output"] for c in base["calls"]]
        grade = read(scored(ref))
        worst = grade["rows"][0][m]["upper"]
        for c in x["calls"]:
            worst = max(worst, grade["rows"][c["event"]][m]["upper"])
            key = (k, s, c["k"])
            observed[key] = worst
            points.setdefault(key, []).append(c)
    stats = []
    for (k, s, q), v in points.items():
        assert len(v) == 4
        b = observed[k, s, q]
        row = dict(
            run=k,
            method=s,
            k=q,
            planned=JOBS[k]["M"],
            guarded=b,
            pass_prefix=int(b < 0.01),
            rss=max(c["rss"] for c in v),
            bond=max(max(c["bonds"]) for c in v),
        )
        for f, field in [("cpu", "cpu_sum"), ("wall", "elapsed")]:
            times = [c[field] for c in v]
            row.update({f: median(times), f + "_min": min(times), f + "_max": max(times)})
        stats.append(row)
    write("cost.csv", stats)
    # Same CPU envelope for every method. No interpolation or extrapolation.
    grid = []
    for k in SERIAL:
        for b in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
            for m in ORDER:
                subset = [r for r in stats if r["run"] == k and r["method"] == m and r["cpu"] <= b]
                last = subset[-1] if subset else {}
                grid.append(
                    dict(
                        run=k,
                        method=m,
                        cap=b,
                        last=last.get("k", 0),
                        cpu=last.get("cpu"),
                        guarded=last.get("guarded"),
                        accurate=sum(r["pass_prefix"] for r in subset),
                    )
                )
    write("fixed_cost.csv", grid)


if __name__ == "__main__":
    if "--run" in sys.argv:
        run()
    build()
