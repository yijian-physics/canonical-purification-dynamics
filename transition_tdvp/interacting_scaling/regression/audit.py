"""Check every direct transfer against the original clocks and frozen fingerprints."""

import csv, io, json, gzip, sys
from dataclasses import asdict
from .replay import CASES, ARMS, path, HERE, legacy, transfer, tr, ranked, tune, hashlib


def audit(write=False):
    if not __debug__:
        raise RuntimeError("enable assertions")
    with (legacy.HERE / "results.csv").open() as f:
        expected = {(q["name"], q["method"]): q for q in csv.DictReader(f)}
    table = []
    assert len(list((HERE / "logs").glob("*.json.gz"))) == 24
    for i, c in enumerate(CASES):
        clocks = list(tr.legacy.load(c.family, c.prep)[2])
        for arm in (*ARMS, "local"):
            data = json.loads(gzip.decompress(path(i, arm).read_bytes()))
            assert data["case"] == asdict(c) and data["arm"] == arm and data["id"] == i
            assert 0 < data["rss_total"] < 2048 and data["cpu"] > 0
            key = f"direct_{i:02d}"
            ref = expected[key, "ranked" if arm in ("ranked", "tuned") else "new"]
            full = None
            w = None
            swaps = 0
            if arm in ("ranked", "tuned"):
                row = data["info"]
                assert data["policy"] == asdict(
                    tune.policy() if arm == "tuned" else ranked.Policy()
                )
                assert (
                    row["status"] == "complete"
                    and row["complete"]
                    and row["input_hash"] == ref["input"]
                )
                observed = data["rows"]
                common = [q for q in observed if q["checkpoint"]]
                assert [q["t"] for q in common] == clocks
                assert all(a["t"] < b["t"] for a, b in zip(observed, observed[1:]))
                total = row["total_s"]
                obs = row["observer_s"]
                work = row["work_rank"]
                assert row["budget_s"] == tr.budget(c)
                for m in (legacy, legacy.channels, legacy.observer, tr, transfer, ranked, tune):
                    assert (
                        hashlib.sha256(open(m.__file__, "rb").read()).hexdigest()
                        == data["sources"][m.__name__]
                    )
            else:
                assert data["status"] == "complete" and data["budget"] == tr.budget(c)
                assert data["fingerprint"] == ref["input"] and data["clocks"] == clocks
                common = data["check"]
                observed = data["prefix"]
                assert [q["t"] for q in common] == clocks
                seq = [
                    (step, t, k, event.j, event.h)
                    for step, (u, t) in enumerate(zip(clocks, clocks[1:]), 1)
                    for k, event in enumerate(legacy.channels.sequence(c, t - u))
                ]
                assert seq == [(q["step"], q["t"], q["i"], q["j"], q["h"]) for q in observed]
                swaps = sum(q["route_swaps"] for q in observed)
                assert (swaps > 0) == (c.family == "SWSSB")
                assert max(q["defect"] for q in data["history"]) < 1e-8
                w = max(q["w"] for q in observed)
                assert w < c.n
                if arm == "local":
                    full = sum(q["full"] for q in observed)
                    for k, h in data["sources"].items():
                        assert hashlib.sha256((HERE.parent / k).read_bytes()).hexdigest() == h
                    assert (
                        data["policy"]
                        == json.loads((HERE.parent / "policies.json").read_text())["new"]
                    )
                    assert len(data["history"]) == len(seq) + swaps
                total = data["total"]
                obs = data["observation"]
                work = data["bill"]["work_bond"]
            assert 0 < total < tr.budget(c) and 0 < obs < 420
            for q in observed + common:
                assert (
                    abs(
                        q["upper"]
                        - q["error"]
                        - q.get("radius", 0)
                        - q.get("round_guard", 0)
                        - tr.GUARD
                    )
                    < 1e-12
                )
            raw = max(q["upper"] for q in observed)
            endpoint = max(q["upper"] for q in common)
            peak = max(raw, endpoint)
            assert peak >= data["submitted"]["error"] + tr.GUARD - 1e-10
            if arm in ("ranked", "adaptive"):
                assert abs(peak - float(ref["upper"])) < 1e-7
            if arm in ("ranked", "tuned"):
                assert peak < 0.01
            if arm == "local":
                assert (peak < 0.01) == (i in (0, 2))
            table.append(
                dict(
                    id=key,
                    family=c.family,
                    prep=c.prep,
                    arm=arm,
                    n=c.n,
                    peak=peak,
                    passed=peak < 0.01,
                    clock=endpoint,
                    internal=raw,
                    checks=len(observed),
                    first_bad=next((j for j, q in enumerate(observed) if q["upper"] >= 0.01), None),
                    cost=total,
                    observer=obs,
                    wall=data["wall"],
                    cpu=data["cpu"],
                    rss=data["rss_total"],
                    max_bond=max(q["bond"] for q in observed),
                    work=work,
                    width=w,
                    full=full,
                    swaps=swaps,
                )
            )
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    if write:
        (HERE / "summary.csv").write_text(out.getvalue())
    else:
        assert (HERE / "summary.csv").read_text() == out.getvalue()
    print(
        "Transfer regressions",
        {arm: sum(r["passed"] for r in table if r["arm"] == arm) for arm in (*ARMS, "local")},
    )


if __name__ == "__main__":
    audit("--write" in sys.argv)
