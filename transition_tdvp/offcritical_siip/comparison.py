"""Compare reached horizons, every-endpoint accuracy and work across solver families."""

import csv
import gzip
import json
from collections import defaultdict
from .reference_study import OUT, save


def read(name):
    with (OUT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def journal(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def maybe(value):
    return float(value) if value not in ("", None) else None


def trajectories():
    results = []
    for r in read("ring_summary.csv"):
        peak = maybe(r["peak"])
        bound = maybe(r["peak_upper"])
        results.append(
            dict(
                model="ring",
                rate=float(r["alpha"]),
                case=r["case"],
                n=int(r["n"]),
                cap=int(r["cap"]),
                work=int(r["work"]),
                T=float(r["T"]),
                reached=float(r["reached"]),
                complete=r["completed"] == "True",
                steps=int(r["steps"]),
                rejected=int(r["rejected"]),
                peak_lower=max(maybe(r["translation_lower"]) or 0.0, peak or 0.0),
                peak_upper=bound if bound is not None else peak,
                evidence="outward"
                if bound is not None and r["arithmetic"] == "outward"
                else "binary64 gate"
                if bound is not None
                else "every endpoint"
                if peak is not None
                else "lower only",
                timed_seconds=float(r["seconds"]),
                offline_seconds=float(r["offline_seconds"]),
            )
        )
    for p in sorted(OUT.glob("pump_*.json.gz")):
        r = journal(p)["summary"]
        bound = r["accepted_bound"]
        all_scored = r["score_scope"] == "every accepted endpoint"
        results.append(
            dict(
                model="pump",
                rate=r["gamma"],
                case=r["case"],
                n=r["n"],
                cap=r["cap"],
                work=r["work"],
                T=r["T"],
                reached=r["reached"],
                complete=r["complete"],
                steps=r["accepted_steps"],
                rejected=r["rejected"],
                peak_lower=r["observed_lower"],
                peak_upper=bound
                if bound is not None
                else r["observed_upper"]
                if all_scored
                else None,
                evidence="binary64 gate"
                if bound is not None
                else "every endpoint"
                if all_scored
                else "checkpoints",
                timed_seconds=r["evolution_seconds"] + r["certificate_seconds"],
                offline_seconds=r["scoring_seconds"],
            )
        )
    for p in sorted((OUT / "spin").glob("*.gz")):
        if not (p.name.endswith(".guard.gz") or p.name.endswith(".json.gz")):
            continue
        r = journal(p)["summary"]
        gate = "max_bound" in r
        results.append(
            dict(
                model="spin",
                rate=r["gamma"],
                case=r["case"],
                n=r["n"],
                cap=r["cap"],
                work=r["work"],
                T=r["T"],
                reached=r["reached"],
                complete=r["complete"],
                steps=r["accepted"] if gate else r["steps"],
                rejected=r["rejections"] if gate else 0,
                peak_lower=None if gate else r["peak_lower"],
                peak_upper=r["max_bound"] if gate else r["peak_upper"],
                evidence="binary64 gate" if gate else "every endpoint",
                timed_seconds=r["evolution_seconds"] + r["checking_seconds"]
                if gate
                else r["seconds"],
                offline_seconds=0.0 if gate else r["scoring_seconds"],
            )
        )
    for z in results:
        lo, hi = z["peak_lower"], z["peak_upper"]
        if lo is not None and hi is not None and lo > hi + 3e-8:
            raise ValueError(("reversed error interval", z))
        if z["complete"] != (z["reached"] == z["T"]):
            raise ValueError(("horizon", z))
    return results


def threshold_table(paths):
    groups = defaultdict(list)
    for r in paths:
        groups[(r["model"], r["rate"], r["n"], r["T"])].append(r)
    for (model, rate, n, T), runs in sorted(groups.items()):
        for target in (0.001, 0.01):
            passes = [
                r
                for r in runs
                if r["complete"]
                and r["peak_upper"] is not None
                and r["peak_upper"] <= target
            ]
            gated = [r for r in passes if r["evidence"] in ("outward", "binary64 gate")]
            misses = [
                r
                for r in runs
                if r["peak_lower"] is not None and r["peak_lower"] > target
            ]

            # A successful physical solver may be verified afterwards with a costly observer.
            def fastest(options):
                return (
                    min(
                        options, key=lambda r: r["timed_seconds"] + r["offline_seconds"]
                    )
                    if options
                    else {}
                )

            best = fastest(passes)
            guard = min(gated, key=lambda r: r["timed_seconds"]) if gated else {}
            yield dict(
                model=model,
                rate=rate,
                n=n,
                T=T,
                target=target,
                tested=len(runs),
                pass_any=len(passes),
                pass_gated=len(gated),
                miss_by_lower=len(misses),
                incomplete=sum(not r["complete"] for r in runs),
                best_checked_case=best.get("case"),
                cap=best.get("cap"),
                work=best.get("work"),
                evidence=best.get("evidence"),
                peak_upper=best.get("peak_upper"),
                evolution_and_online_seconds=best.get("timed_seconds"),
                offline_seconds=best.get("offline_seconds"),
                best_online_case=guard.get("case"),
                best_online_seconds=guard.get("timed_seconds"),
            )


def rank_summary():
    ref = read("spatial_ranks.csv")
    for model, rate, n in sorted(
        {(r["model"], float(r["gamma"]), int(r["n"])) for r in ref}
    ):
        rs = [
            r
            for r in ref
            if (r["model"], float(r["gamma"]), int(r["n"])) == (model, rate, n)
        ]
        for suffix, target in (("pct", 0.01), ("permil", 0.001), ("tight", 0.0001)):
            thresholds = {}
            for mode in ("necessary", "sufficient"):
                vals = [r[mode + "_" + suffix] for r in rs]
                thresholds[mode] = max(int(v) for v in vals) if all(vals) else None
            yield dict(
                model=model,
                rate=rate,
                n=n,
                times=len(rs),
                first=min(float(r["t"]) for r in rs),
                last=max(float(r["t"]) for r in rs),
                target=target,
                **thresholds,
            )


if __name__ == "__main__":
    paths = trajectories()
    save("trajectory_comparison.csv", paths)
    save("accuracy_targets.csv", threshold_table(paths))
    save("sampled_rank_ranges.csv", rank_summary())
    print(len(paths), "connected trajectories")
