"""Regrade every diagnostic against its frozen bank metadata."""

import csv, io, json, sys
from .run import HERE, ARMS, SERIES, LIMIT, dest, source_hash
from .more import EXTRA, TWO
from ..bank.build import INDEX


def audit(write=False):
    if not __debug__:
        raise RuntimeError("assertions required")
    rows = []
    cases = {**SERIES, **EXTRA}
    controls = {**ARMS, "two": TWO}
    bank = json.loads(INDEX.read_text())
    log = {}
    for key, arms in cases.items():
        meta = bank[key]
        for arm in arms:
            f = dest(key, arm)
            d = json.loads(f.read_text())
            log[key, arm] = d
            assert d["backend"] == "proper-block" and d["source"] == source_hash()
            assert (d["key"], d["arm"], d["opts"]) == (key, arm, controls[arm])
            assert d["input"] == meta["hash"] == d["prefix"][0]["digest"]
            assert d["wall"] <= d["limit"] == LIMIT and d["rss"] < 2048
            trace = d["prefix"]
            calls = d["calls"]
            assert len(trace) == len(calls) + 1
            assert [x["j"] for x in calls] == [x["j"] for x in meta["maps"]][: len(calls)]
            for x in trace:
                assert x["herm"] < 1e-10 and abs(x["raw"] + 2e-6 - x["upper"]) < 1e-12
            assert max(x["upper"] for x in trace) == d["peak"]
            assert all(x["upper"] < 0.01 for x in trace[:-1])
            assert d["status"] == ("complete" if d["peak"] < 0.01 else "grade")
            if d["status"] == "complete":
                assert len(calls) == len(meta["maps"])
            for c in calls:
                assert c["width"] < meta["n"]
                assert c["left"] <= c["j"] <= c["left"] + c["width"] - meta["d"]
                assert c["edge_hits"] <= c["edge_sites"] == meta["n"] - c["width"]
            steps = [s for x in calls for s in x["details"]]
            rows.append(
                dict(
                    key=key,
                    arm=arm,
                    status=d["status"],
                    seconds=d["wall"],
                    cpu=d["cpu"],
                    observer=d["observer"],
                    rss=d["rss"],
                    peak=d["peak"],
                    defect=trace[-1]["defect"],
                    width=max(x["width"] for x in calls),
                    dim=max(x["dim"] for x in calls),
                    bond=max(x["rank"] for x in calls),
                    work=max(x["work_bond"] for x in calls),
                    corrections=len(steps),
                    iterations=sum(x["iterations"] for x in steps),
                    products=sum(x["matvecs"] for x in calls),
                    edge_hits=sum(x["edge_hits"] for x in calls),
                    edge_bytes=max(x["edge_bytes"] for x in calls),
                    stationary=max(x["cache"] for x in steps),
                    max_relative=max(x["relative"] for x in steps),
                    first_miss=calls[-1]["j"] if d["peak"] >= 0.01 else "",
                )
            )
    for key in ["l7v0.5k2", "l7v0.5k6"]:
        a, b = log[key, "plain"], log[key, "rebuild"]
        assert abs(a["peak"] - b["peak"]) < 1e-10
        assert [q["edge_hits"] for q in a["calls"]] == [0, 2, 2]
        assert all(not q["edge_hits"] for q in b["calls"])
    assert len(rows) == len(list((HERE / "logs").glob("*.json"))) == 23
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    target = HERE / "summary.csv"
    if write:
        target.write_text(f.getvalue())
    else:
        assert target.read_text() == f.getvalue()
    print(
        "Proper block diagnostic",
        len(rows),
        "cold attempts",
        sum(r["status"] == "complete" for r in rows),
        "passes",
    )


if __name__ == "__main__":
    audit("--write" in sys.argv)
