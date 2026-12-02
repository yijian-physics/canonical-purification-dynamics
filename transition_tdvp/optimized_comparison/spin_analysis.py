"""Read-only archive replay and benchmark tables for S120."""

import csv
from collections import defaultdict
import gzip
import json
from statistics import median
import numpy as np
from factor_tdvp.tangent_solver import tn
from ..vacuum_spatial_tdvp.observers import score
from .spin_runs import OUT, aggregate


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def main():
    aggregate()
    data = []
    archived = 0
    for file in sorted(OUT.glob("*.json.gz")):
        with gzip.open(file, "rt") as f:
            p = json.load(f)
        cfg, rows, scores, s = p["config"], p["rows"], p["scores"], p["summary"]
        assert rows[0]["kind"] == "vacuum" and scores[0]["t"] == 0
        assert len([r for r in rows if r["kind"] == "opening"]) == 1
        accepted = [r for r in rows if r["kind"] == "tdvp"]
        assert len(accepted) == s["steps"] and all(
            len(r["stages"]) == cfg["rk"] for r in accepted
        )
        grid = [r["t"] for r in rows if r["kind"] in ("vacuum", "opening", "tdvp")]
        assert (
            all(t1 > t0 for t0, t1 in zip(grid, grid[1:]))
            and abs(grid[-1] - s["reached"]) < 1e-12
        )
        if cfg["every"]:
            assert np.allclose(grid, [r["t"] for r in scores])
        assert (s["status"] == "complete") == (abs(s["target"] - s["reached"]) < 1e-12)
        assert all(0 <= r["lower"] <= r["upper"] + 2e-12 for r in scores)
        assert abs(s["peak_upper"] - max(r["upper"] for r in scores)) < 1e-12
        if cfg["strict"]:
            bounds = {
                r["t"]: r["upper"] for r in rows if r["kind"] in ("tdvp", "opening")
            }
            assert all(
                r["upper"] <= bounds[r["t"]] + 1e-8 for r in scores if r["t"] > 0
            )
        path = file.with_suffix("").with_suffix(".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                n = int(z["n"])
                clock = {r["t"]: r for r in scores}
                for i, t in enumerate(z["times"]):
                    x = tn.MPS(n)
                    x.tensors = [z[f"r{i}_{j}"] for j in range(n)]
                    x.max_bond = x.bond_dimension()
                    x.center = n - 1
                    assert abs(tn.norm(x) - 1) < 1e-8
                    if n <= 6:
                        actual = score("s120", float(t), x, basis="x")["signed_actual"]
                        assert np.isclose(
                            actual, clock[t]["upper"], rtol=1e-8, atol=1e-10
                        )
                    archived += 1
        data.append(p)
    sizes = sorted({(p["summary"]["n"], p["summary"]["target"]) for p in data})
    records = []
    for n, t in sizes:
        for arm in ("S-PCG", "S-II-P"):
            cases = [
                p["summary"]
                for p in data
                if p["summary"]["n"] == n
                and p["summary"]["target"] == t
                and p["summary"]["arm"] == arm
                and not p["summary"]["strict"]
            ]
            for channel, up, lo in [
                ("path", "peak_upper", "peak_lower"),
                ("endpoint", "end_upper", "end_lower"),
            ]:
                for tol in (1e-2, 1e-3, 1e-4, 1e-5):
                    wins = [
                        r for r in cases if r["status"] == "complete" and r[up] <= tol
                    ]
                    if wins:
                        fast = min(wins, key=lambda r: r["evolution_seconds"])
                        records.append(
                            dict(
                                n=n,
                                target=t,
                                arm=arm,
                                observable=channel,
                                tol=tol,
                                classification="observed success",
                                fastest_seconds=fast["evolution_seconds"],
                                min_cap=min(r["cap"] for r in wins),
                                fastest=fast["case"],
                                rss_mib=fast["rss_mib"],
                                score=fast[up],
                                peak_scope=fast["peak_scope"],
                            )
                        )
                    elif cases:
                        complete = [r for r in cases if r["status"] == "complete"]
                        flag = (
                            "censored"
                            if not complete
                            else (
                                "measured failure"
                                if all(r[lo] > tol for r in complete)
                                else "unresolved"
                            )
                        )
                        records.append(
                            dict(
                                n=n,
                                target=t,
                                arm=arm,
                                observable=channel,
                                tol=tol,
                                classification=flag,
                            )
                        )
    write("targets.csv", records)
    groups = defaultdict(list)
    for p in data:
        cfg = p["config"]
        s = p["summary"]
        if cfg["policy"] == "repeat-isolated":
            groups[(cfg["n"], cfg["arm"], cfg["cap"], cfg["target"])].append(s)
    repeats = []
    for (n, arm, cap, target), group in sorted(groups.items()):
        times = [s["evolution_seconds"] for s in group]
        rss = [s["rss_mib"] for s in group]
        repeats.append(
            dict(
                n=n,
                arm=arm,
                cap=cap,
                target=target,
                repetitions=len(times),
                peak=max(s["peak_upper"] for s in group),
                median_seconds=median(times),
                min_seconds=min(times),
                max_seconds=max(times),
                median_rss_mib=median(rss),
                min_rss_mib=min(rss),
                max_rss_mib=max(rss),
            )
        )
    write("repeats.csv", repeats)
    check = dict(
        cases=len(data),
        archived_roots=archived,
        completed=sum(p["summary"]["status"] == "complete" for p in data),
        steps=sum(p["summary"]["steps"] for p in data),
        force_stages=sum(len(r.get("stages", [])) for p in data for r in p["rows"]),
        scored=sum(len(p["scores"]) for p in data),
        strict_cases=sum(bool(p["config"]["strict"]) for p in data),
    )
    (OUT / "verification.json").write_text(json.dumps(check, indent=2) + "\n")
    print(check)


if __name__ == "__main__":
    main()
