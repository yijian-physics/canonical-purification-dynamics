"""Pack complete finite-ring journals, compare passing profiles and emit replay commands."""

import argparse
import csv
import gzip
import json
import shlex
import sys
from collections import defaultdict
from .study import OUT

ARCHIVE = OUT / "finite_trajectories.jsonl.gz"
PATS = ("trajectory_*.json.gz", "adaptive_*.json.gz", "baseline_*.json.gz")


def packed():
    with gzip.open(ARCHIVE, "rt") as f:
        for line in f:
            yield json.loads(line)


def pack():
    # Merge new or rerun profiles by name, preserving any archived-only cases.
    data = {row["profile"]: row for row in packed()} if ARCHIVE.exists() else {}
    for pat in PATS:
        for path in OUT.glob(pat):
            with gzip.open(path, "rt") as f:
                record = json.load(f)
            record["profile"] = path.name
            data[path.name] = record
    if not data:
        raise ValueError("no finite-size journals to archive")
    tmp = ARCHIVE.with_suffix(".tmp")
    with gzip.GzipFile(filename=str(tmp), mode="wb", mtime=0) as stream:
        for key in sorted(data):
            record = data[key]
            s, points = record["summary"], record["scores"]
            times = [r["t"] for r in points]
            if (
                times[0] != 0
                or times[-1] != s["reached"]
                or any(t1 <= t0 for t0, t1 in zip(times, times[1:]))
            ):
                raise ValueError(f"invalid physical clocks in {key}")
            if (
                "peak" in s
                and abs(s["peak"] - max(r["signed"] for r in points)) > 1e-10
            ):
                raise ValueError(f"incorrect peak in {key}")
            stream.write(
                (
                    json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
                ).encode()
            )
    tmp.replace(ARCHIVE)
    print(len(data), "archived profiles")


def method_name(s):
    return s["method"] + ("-" + s["backend"] if "backend" in s else "")


def tables():
    groups = defaultdict(list)
    allrows = []
    for journal in packed():
        s = journal["summary"]
        method = method_name(s)
        row = dict(
            profile=journal["profile"],
            method=method,
            n=s["n"],
            prep=s["prep"],
            alpha=s["alpha"],
            cap=s.get("cap"),
            layout=s.get("layout"),
            left=s.get("left"),
            right=s.get("right"),
            schedule=s.get("schedule", "spatial")
            if s["method"] == "conditional"
            else None,
            dt=s.get("dt"),
            atol=s.get("atol"),
            radius_policy=s.get("policy", "gate")
            if s["method"] == "adaptive"
            else None,
            metric=s.get("metric"),
            mean_radius=s.get("mean_radius"),
            tau=s.get("tolerance"),
            T=s["horizon"],
            reached=s["reached"],
            peak=s.get("peak"),
            terminal=journal["scores"][-1].get("signed"),
            peak_unsigned=s.get("peak_unsigned"),
            peak_sign_drift=s.get("peak_gauge"),
            physical_gate_discarded=s.get("discarded"),
            seam_discarded=s.get("seam_discarded"),
            peak_bond=s.get("peak_bond"),
            cpu_s=s.get("cpu_s"),
            rss_mib=s.get("rss_mib"),
            steps=s["steps"],
            actions=s["actions"],
        )
        allrows.append(row)
        if s.get("peak") is not None:
            groups[
                (row["n"], row["prep"], row["alpha"], row["T"], row["method"])
            ].append(row)

    def save(name, rows):
        with (OUT / name).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    save("finite_summary.csv", allrows)
    comparisons = []
    for (n, prep, alpha, T, method), cases in sorted(groups.items()):
        for target in (0.01, 0.001):
            ok = [s for s in cases if s["reached"] == T and s["peak"] <= target]
            fast = min(ok, key=lambda s: s["cpu_s"], default={})
            compact = min(
                ok,
                key=lambda s: (
                    (s["left"] or 0) + (s["right"] or 0),
                    s.get("cap") or 0,
                    s["cpu_s"],
                ),
                default={},
            )
            comparisons.append(
                dict(
                    n=n,
                    prep=prep,
                    alpha=alpha,
                    T=T,
                    method=method,
                    target=target,
                    attempts=len(cases),
                    met=len(ok),
                    fastest=fast.get("profile"),
                    peak=fast.get("peak"),
                    cpu_s=fast.get("cpu_s"),
                    rss_mib=fast.get("rss_mib"),
                    smallest_window_then_cap=compact.get("profile"),
                    left=compact.get("left"),
                    right=compact.get("right"),
                    cap=compact.get("cap"),
                )
            )
    save("matched.csv", comparisons)


def command(record):
    s = record["summary"]
    method = s["method"]
    n, a, p, c = s["n"], s["alpha"], s["prep"], s.get("cap") or 0
    if method == "conditional":
        m = "trajectory"
        args = [
            n,
            a,
            p,
            s["left"],
            s["right"],
            c,
            "--backend",
            s["backend"],
            "--dt",
            s["dt"],
            "--horizon",
            s["horizon"],
            "--schedule",
            s.get("schedule", "spatial"),
        ]
        if s.get("split_observer", "split_only" in record["scores"][-1]):
            args.append("--split")
        if s.get("layout"):
            args.extend(["--layout", s["layout"]])
        if s.get("clock"):
            args.extend(["--clock", s["clock"]])
    elif method == "adaptive":
        m = "adaptive"
        args = [
            n,
            a,
            p,
            c,
            s["left"],
            s["tolerance"],
            s["metric"],
            "--backend",
            s["backend"],
            "--policy",
            s.get("policy", "gate"),
            "--dt",
            s["dt"],
            "--horizon",
            s["horizon"],
        ]
        if s.get("layout"):
            args.extend(["--layout", s["layout"]])
    elif method == "siip-large":
        m = "large_siip"
        args = [
            n,
            a,
            c,
            "--iterations",
            s.get("iterations", 96),
            "--horizon",
            s["horizon"],
            "--seconds",
            s["seconds_budget"],
            "--atol",
            s["atol"],
        ]
    else:
        m = "baseline"
        args = [method, n, a, p, c, "--horizon", s["horizon"]]
        if method == "original":
            args.extend(["--dt", s["dt"], "--region", s["region"]])
        else:
            args.extend(
                ["--atol", s["atol"], "--seconds", s.get("seconds_budget", 180.0)]
            )
    return shlex.join(["python3", "-m", f"{__package__}.{m}", *map(str, args)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["pack", "tables", "commands", "show"])
    p.add_argument("profile", nargs="?")
    args = p.parse_args()
    if args.action == "pack":
        pack()
        tables()
    elif args.action == "tables":
        tables()
    else:
        found = False
        for j in packed():
            if args.profile and j["profile"] != args.profile:
                continue
            print(command(j) if args.action == "commands" else json.dumps(j, indent=2))
            found = True
        if not found:
            sys.exit("profile not found in published archive")
