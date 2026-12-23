"""Independent clock, sign-score, setup and accounting checks on transfer probes."""

from pathlib import Path
import csv
import math
from collections import defaultdict

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / (name + ".csv")).open() as f:
        for row in csv.DictReader(f):
            assert int(row["n"]) == 6
            for k, v in row.items():
                if k not in ("family", "prep", "solver"):
                    assert math.isfinite(float(v)), (k, v)
            yield (row["family"], row["prep"], row["solver"]), row


def verify():
    groups = defaultdict(list)
    for key, row in rows("transfer_endpoints"):
        groups[key].append(row)
    runs = list(rows("transfer"))
    wanted = [
        ("SWSSB", "seeded"),
        ("SWSSB", "pair"),
        ("S120", "biased"),
        ("S120", "pair"),
        ("pump", "thermal"),
        ("pump", "vacuum"),
    ]
    assert len(runs) == len(groups) == 12
    assert (
        set(groups)
        == set(k for k, r in runs)
        == {(f, p, s) for f, p in wanted for s in ("legacy", "full-core")}
    )
    for (f, p, s), run in runs:
        data = groups[f, p, s]
        t = [float(x["t"]) for x in data]
        e = [float(x["error"]) for x in data]
        clocks = (
            [i / 4 for i in range(5)]
            if f == "SWSSB"
            else [i / 8 for i in range(9)]
            if f == "S120"
            else [0.001, 0.125, 0.25, 0.375, 0.5]
            if p == "vacuum"
            else [1.0 + i / 8 for i in range(5)]
        )
        assert len(t) == int(run["steps"]) + 1
        assert t[0] == clocks[0] and t[-1] == clocks[-1] and set(clocks) <= set(t)
        assert all(x < y for x, y in zip(t, t[1:]))
        assert int(run["forces"]) >= 4 * int(run["steps"])
        assert float(run["peak"]) == max(e) and float(run["peak_t"]) == t[e.index(max(e))]
        assert float(run["final"]) == e[-1]
        assert max(float(x["negative"]) for x in data) == float(run["worst_negative"])
        assert min(e) >= 0 and max(e) < 0.01, (f, p, s, max(e))
        assert max(float(r[k]) for r in data for k in ("skew", "norm_drift")) < 1.0e-10
    table = dict(runs)
    repeated = list(rows("transfer_timing"))
    assert len(repeated) == 36
    assert {(k, int(row["repeat"])) for k, row in repeated} == {
        (k, i) for k in groups for i in (1, 2, 3)
    }
    for k, row in repeated:
        assert row["peak"] == table[k]["peak"]
        assert float(row["seconds"]) > 0
    refined = list(rows("transfer_refinement"))
    assert len(refined) == 12 and {(k, int(row["subdivisions"])) for k, row in refined} == {
        ((f, p, "full-core"), i) for f, p in wanted for i in (2, 4)
    }
    print("Verified", len(runs), "transfer paths at", sum(map(len, groups.values())), "endpoints")


if __name__ == "__main__":
    verify()
