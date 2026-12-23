"""Validate solver digests, schedules, locality and grouped evidence on Test B."""

from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import numpy as np

from .physics import sources, HERE, DEPTHS, CASES, sequence
from .batch import groups
from .extend import EXTRA
from .run import LIMIT, save, swap
from .span import diagnose
from .timing import jobs


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return list(csv.DictReader(f))


def inventory():
    yield from groups()
    for seed in EXTRA:
        yield "extended", "preserve", seed


def verify(r):
    num = lambda key: float(r[key])
    n, j, w, R = [int(r[k]) for k in ("n", "j", "W", "R")]
    expected = 2e-6 * (2 if n == 16 else 1) + 2e-8 + num("conversion")
    assert abs(expected - num("margin")) < 1e-13
    assert 0 < num("rss_mib") < 2048
    assert num("conversion") < 1e-10 and num("cost") > 0 and num("prep") > 0 and num("observer") > 0
    assert abs(num("total") - num("cost") - num("prep")) < 1e-11
    assert abs(num("ci") - num("co") - num("loss")) < 1e-10
    assert (
        num("loss") >= -1e-10
        and num("optimum") <= np.sqrt(max(0, -2 * np.expm1(-num("loss") / 2))) + 2e-7
    )
    assert abs(num("ci4") - num("co4") - num("loss4")) < 1e-10
    assert num("geometry_drift") < 2e-7 and num("spectra_error") < 1e-11
    assert num("motion_drift") < 1e-7 and num("sylvester_bound") < 1e-5
    if r["mode"] == "preserve":
        assert num("fit_drift") < 1e-10
    if n == 11:
        assert num("iso_error") < 1e-12 and num("window_error") < 1e-10
    err = [float(k) for k in r["errors"].split()]
    assert err[0] < 1e-11 and abs(max(err) - num("peak")) < 1e-11
    upper = num("peak") + num("margin")
    assert abs(upper - num("upper")) < 1e-11
    complete = r["status"] == "complete" and num("last") == 0.125 and num("cost") <= LIMIT
    status = (
        "pass"
        if complete and upper < 0.01
        else "loss"
        if num("peak") - num("margin") >= 0.01
        else "budget"
        if not complete
        else "inconclusive"
    )
    assert status == r["decision"] and str(complete) == r["complete"]
    if r["arm"] == "ranked":
        assert (r["backend"] == "orbit") == (n == 16)
        return
    assert num("w") <= num("r") <= num("query_r") < n
    assert num("max_unitary_defect") < 1e-8 and num("depth") == 1
    sites = set()
    for item in r["queried"].split():
        l, a, off, b = [int(k) for k in item.replace("@", ":").split(":")]
        assert j + 1 - R // 2 <= off <= l <= j < j + 2 <= l + a <= off + b <= j + 1 + R // 2
        assert a <= (6 if r["arm"] == "6/8" else 4)
        assert b <= (8 if r["arm"] == "6/8" else 6)
        sites.update(range(off, off + b))
    assert len(sites) == num("query_r") and min(sites) == num("query_lo")
    assert num("fits") == len(r["queried"].split())
    assert num("actual_opt") <= min(num("before"), num("fresh")) + 2e-7
    assert abs(num("before") - err[-1]) <= num("displacement") + 1e-7
    if num("w") == w:
        assert abs(num("actual_loss") - num("loss")) < 1e-10


def audit(where=HERE / "data", destination=HERE):
    assert __debug__
    sources()
    for name in ("frozen.sha256", "extension.sha256", "timing.sha256"):
        for line in (HERE / name).read_text().splitlines():
            key, path = line.split()
            assert sha256((HERE.parents[2] / path).read_bytes()).hexdigest() == key
    saved = read(where / "swap.csv")
    for a, b in zip(saved, swap()):
        for k in a:
            assert abs(float(a[k]) - b[k]) < 1e-8
    assert (
        len(saved) == 2 and float(saved[0]["fitted"]) < 0.001 and float(saved[1]["fitted"]) > 0.02
    )
    all_rows = []
    all_cuts = []
    for case, mode, seed in inventory():
        rows, detail = [
            read(where / f"{case}-{mode}-{seed}-{key}.csv.gz") for key in ("rows", "cuts")
        ]
        n = 11 if case == "extended" else 16 if case.startswith("bridge") else 7
        arms = ["v2", "4/6", "ranked"]
        if n == 16:
            arms.insert(2, "6/8")
        if seed % 2 == 0:
            arms.reverse()
        assert len(rows) == len(arms) * len(DEPTHS)
        assert len(detail) == 3 * (n - 1) * len(DEPTHS)
        counts = (
            np.cumsum([len(z) for z in sequence(case, mode, seed)])
            if n != 11
            else 2 * np.arange(17)
        )
        for d in DEPTHS:
            select = [r for r in rows if int(r["d"]) == d]
            assert [r["arm"] for r in select] == arms
            assert len({r["setup_digest"] for r in select}) == 1
            for r in select:
                assert (r["case"], r["mode"], int(r["seed"])) == (case, mode, seed)
                assert int(r["n"]) == n and int(r["ops"]) == counts[d]
                assert (
                    tuple(float(r[key]) for key in ("tau", "p", "V"))
                    == CASES["uncoupled" if n == 11 else case][:3]
                )
                verify(r)
                for k in ("ci", "co", "loss", "motion", "optimum"):
                    assert abs(float(r[k]) - float(rows[0][k])) < 2e-7
            for key in ("input", "goal", "update"):
                block = [r for r in detail if int(r["d"]) == d and r["kind"] == key]
                assert [int(r["cut"]) for r in block] == list(range(1, n))
                assert sum(int(r["r001"]) for r in block) == int(select[0][key + "_sum001"])
                expected = float(select[0]["motion"]) if key == "update" else 1
                assert all(abs(float(r["norm"]) - expected) < 1e-10 for r in block)
        all_rows.extend(rows)
        all_cuts.extend(detail)
    stats = defaultdict(list)
    for r in all_rows:
        stats[r["case"], r["mode"], r["arm"], int(r["d"])].append(r)
    summary = []
    for (case, mode, arm, d), rows in stats.items():
        base = stats[case, mode, arm, 0]
        assert len(rows) == 5 and [x["seed"] for x in rows] == [x["seed"] for x in base]
        s = dict(
            case=case, mode=mode, arm=arm, d=d, passes=sum(r["decision"] == "pass" for r in rows)
        )
        for k in (
            "upper",
            "loss",
            "motion",
            "optimum",
            "bond",
            "fit_bond",
            "input_r001",
            "input_sum001",
            "update_r001",
            "cost",
            "total",
            "prep",
            "rss_mib",
            "fit_drift",
        ):
            vals = [float(r[k]) for r in rows]
            s[k] = np.median(vals)
            if k in ("cost", "upper"):
                s[k + "_min"] = min(vals)
                s[k + "_max"] = max(vals)
        ratios = [
            float(r["cost"]) / float(b["cost"])
            for r, b in zip(rows, base)
            if r["decision"] == b["decision"] == "pass"
        ]
        if len(ratios) == 5:
            s.update(paired=np.median(ratios), paired_min=min(ratios), paired_max=max(ratios))
        summary.append(s)
    timing = defaultdict(dict)
    for i, (case, seed, d) in enumerate(jobs()):
        (rep,) = read(where / "timing" / f"{i:02d}.csv")
        mode = "preserve" if case == "extended" else "change"
        r = next(x for x in stats[case, mode, "ranked", d] if int(x["seed"]) == seed)
        assert float(rep["rss_mib"]) < 2048
        for k in (
            "case",
            "seed",
            "d",
            "setup_digest",
            "final_digest",
            "backend",
            "status",
            "last",
            "errors",
            "margin",
            "upper",
            "max_dim",
            "matvecs",
        ):
            assert rep[k] == r[k], (case, seed, d, k)
        assert (
            float(rep["upper"]) < 0.01
            and 0 < float(rep["cost"]) <= LIMIT
            and float(rep["prep"]) > 0
        )
        assert abs(float(rep["total"]) - float(rep["cost"]) - float(rep["prep"])) < 1e-11
        timing[case, seed][d] = rep
    pairs = []
    for (case, seed), q in timing.items():
        rec = dict(case=case, seed=seed, first=next(iter(q)))
        for k in ("cost", "total", "prep", "rss_mib", "matvecs", "per_action_s", "upper"):
            rec[k + "_0"], rec[k + "_16"] = map(float, (q[0][k] or 0, q[16][k] or 0))
        rec["ratio"] = rec["cost_16"] / rec["cost_0"]
        pairs.append(rec)
    save(destination / "timing.csv", pairs)
    independent = list(diagnose())
    for e in independent:
        r = next(
            x
            for x in all_rows
            if x["case"] == "uncoupled"
            and x["arm"] == "v2"
            and int(x["d"]) == e["d"]
            and int(x["seed"]) == e["seed"]
        )
        assert e["rank"] == int(r["gate_rank"]) == 8 * (1 + e["d"])
        assert abs(e["outside"] - float(r["outside"])) < 1e-10
        assert max(abs(float(r[k]) - e["error"]) for k in ("fresh", "before", "peak")) < 1e-7
        assert e["missing"] > 0.1 if not e["d"] else e["outside"] < 1e-10
    save(destination / "span.csv", independent)
    save(destination / "summary.csv", summary)
    print(
        "scramble",
        len(all_rows),
        len(all_cuts),
        Counter((r["arm"], r["decision"]) for r in all_rows),
    )
    return all_rows, all_cuts


if __name__ == "__main__":
    audit()
