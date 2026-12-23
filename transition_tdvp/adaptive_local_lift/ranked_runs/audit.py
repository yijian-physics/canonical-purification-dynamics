"""Audit fresh ranked comparisons and tabulate both consecutive and standalone scores."""

import argparse
from functools import lru_cache
from hashlib import sha1
import json
from pathlib import Path
import subprocess
import numpy as np

from . import early, extra, dense13, validate, holdout_v2
from ...rank_controlled_siip import audit as previous
from ...scaling_adaptive_siip import cross, cross_audit
from ...adaptive_spatial_siip import crossing_audit as old, crossing as c

HERE = Path(__file__).parent
REPO = HERE.parents[2]
read = old.read
GRID = [f"primary_{n}_{v:g}" for n in [5, 7, 9] for v in [0.0, 0.5]] + [
    f"large_{n}_0" for n in (17, 33, 65)
]


@lru_cache(None)
def pin():
    entries = subprocess.check_output(["git", "ls-tree", "-r", early.PIN], cwd=REPO, text=True)
    return {line.split("\t")[1]: line.split()[2] for line in entries.splitlines()}


@lru_cache(None)
def verify_blob(name):
    data = (REPO / name).read_bytes()
    key = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    assert key == pin()[name], name


def context(path):
    m = json.loads((path / "run.json").read_text())
    previous.sources(m["files"], early.ranked)
    for name in m["files"]:
        verify_blob(name)
    assert m["solver"] == early.ranked.__name__
    assert m["policy"] == vars(early.ranked.Policy())
    assert 0 < m["high_water_mib"] < 2048
    return m


def validate_early(path, n, m, steps, calls, layers):
    A, B = early.schedule(n)
    assert m["driver"] == cross.digest(Path(early.__file__))
    assert m["pin"] == early.PIN and m["A"] == A and m["B"] == B
    assert m["seconds"] == extra.BUDGET[n] and m["layer_seconds"] == early.LAYER_BUDGET
    if n == 13:
        assert (path / "adapter.sha256").read_text().strip() == cross.digest(Path(dense13.__file__))
    if n == 65:
        assert (path / "adapter.sha256").read_text().strip() == cross.digest(Path(extra.__file__))
    a = [x for x in steps if x["phase"] == "A"]
    assert [x["t"] for x in a if x["t"] in A] == [t for t in A if t <= a[-1]["t"]]
    assert all(x["t"] < y["t"] for x, y in zip(a, a[1:]))
    assert [r["t"] for r in layers] == [t for t in B if t <= a[-1]["t"]]
    assert len(steps) == sum(x["accepted"] + 1 for x in calls)
    assert calls[0]["phase_id"] == "A" and len(a) == calls[0]["accepted"] + 1
    assert (a[-1]["t"] == A[-1]) == (calls[0]["status"] == "complete")
    assert all(x["phase_id"] == "B" for x in calls[1:])
    for x in steps:
        assert len(bytes.fromhex(x["digest"])) == 32
        assert x["observer_s"] > 0 and 0.0 <= x["drift"] <= x["error"] + 2e-7
        assert 0.0 <= x["skew"] <= 2 * x["error"] + 2e-7
        assert 1 <= x["bond"] <= 80 and x["delta"] >= old.GUARD and x["error"] >= 0
        assert x["p"] == (0.0 if x["final"] else -0.5 * np.expm1(-2 * x["u"]))
        if n <= 13:
            assert x["quality"] == "dense Taylor" and x["delta"] < 3.0e-6
        elif x["t"] <= 0.04:
            radius = (
                early.ref.radius
                if x["t"] <= early.reference.MATCH
                else early.reference.short.radius
            )
            assert x["quality"] == "bounded split"
            assert x["delta"] == old.GUARD + min(radius(n, x["t"]), early.phase.radius(n, x["t"]))
        else:
            assert (
                n == 17
                and x["phase"] == "A"
                and x["quality"] in ("weighted Taylor", "coupled Taylor")
            )
    for row in layers:
        t = row["t"]
        z = next(x for x in a if x["t"] == t)
        assert z["elapsed_s"] == row["spin_s"]
        charged = [q for q in calls[1:] if q["time_id"] == t]
        assert [q["k_id"] for q in charged] == list(range(len(charged)))
        assert 0 <= row["layer_s"] - sum(q["measured_s"] for q in charged) < 0.1
        assert len(charged) <= n // 2 and row["done"] == sum(
            q["status"] == "complete" for q in charged
        )
        if row["done"] != n // 2:
            assert row["layer_s"] >= early.LAYER_BUDGET or charged[-1]["status"] != "complete"
        for q in charged:
            k = q["k_id"]
            seq = [x for x in steps if x["k"] == k and x["t"] == t]
            assert len(seq) == q["accepted"] + 1
            assert seq[0]["digest"] == z["digest"] and seq[0]["u"] == 0
            assert [x["idx"] for x in seq] == list(range(len(seq)))
            assert all(x["u"] < y["u"] for x, y in zip(seq, seq[1:]))
            assert sum(x["final"] for x in seq) == int(q["status"] == "complete")
            if q["status"] == "complete":
                assert seq[-1]["final"] and abs(seq[-1]["u"] - c.exposure(t, 9.0)[0]) < 1.0e-12
            z = seq[-1]


def tighten(steps):
    """Recompute each bound and apply the strongest to the original distance."""
    q = next(x for x in steps if x["phase"] == "A" and x["t"] == 0.12)
    assert q["quality"] == "weighted Taylor"
    costs = 0.0
    bounds = []
    for name in ["refine", "higher", "grouped", "prototype", "paired_weight"]:
        batch = read(HERE, name + ".csv")
        costs += batch[-1]["cumulative_s"]
        for r in batch:
            assert r["t"] == q["t"] and 0 < r["rss_mib"] < 2048
            _, k, tail = early.reference.coupled.degree(8, q["t"], 1.0e-13)
            assert abs(tail - r["tail"]) < 1.0e-20 and k == r["degree"]
            assert min(r[f] for f in ["weighted", "gap", "sign", "cut", "rounding"]) >= 0
            d = (
                np.sqrt(256 * (tail + r["rounding"] + r["cut"]) + r["weighted"])
                + (1 + np.sqrt(2)) * r["sign"]
            )
            assert abs(d - r["delta"]) < 1.0e-14 and abs(d + r["gap"] - r["total"]) < 1.0e-14
            if name != "prototype":
                bounds.append(d + r["gap"] + old.GUARD)
    assert abs(bounds[0] - q["delta"]) < 1.0e-10
    q["original_delta"] = q["delta"]
    q["delta"] = min(bounds)
    return costs


def peak(rows):
    return max(x["error"] + x["delta"] for x in rows)


def classify(rows):
    if peak(rows) < 0.01:
        return "pass"
    return "failed" if any(x["error"] - x["delta"] >= 0.01 for x in rows) else "inconclusive"


def compose(n, v, steps, calls, layers, m):
    spins = [x for x in steps if x["phase"] == "A"]
    baths = [x for x in steps if x["phase"] == "B"]
    obs = (
        sum(x["observer_s"] for x in steps) if n > 9 and v else sum(x["observer_s"] for x in calls)
    )
    ledger = []
    spent = 0.0
    verified = 0.0
    full = True
    for rec in layers:
        t = rec["t"]
        a = [x for x in spins if x["t"] <= t]
        b = [x for x in baths if x["t"] == t]
        assert a[-1]["t"] == t
        prefix = a + [x for x in baths if x["t"] <= t]
        complete = sum(x["final"] for x in b) == n // 2
        full = full and complete
        status = classify(prefix) if full else "resource stop"
        passed = status == "pass"
        if passed:
            verified = t
        spent += rec["layer_s"]
        elapsed = (
            rec["spin_s"]
            if t != spins[-1]["t"] or calls[0]["status"] != "complete"
            else calls[0]["measured_s"]
        )
        ledger.append(
            dict(
                n=n,
                V=v,
                t=t,
                spin_s=elapsed,
                layer_s=rec["layer_s"],
                standalone_s=elapsed + rec["layer_s"],
                amortized_s=elapsed + spent,
                a_error=a[-1]["error"],
                a_upper=peak(a),
                b_error=b[-1]["error"] if b else "",
                b_upper=peak(b) if b else "",
                upper=peak(prefix),
                instant_upper=peak(a + b),
                status=status,
                passed=passed,
                verified_to=verified,
                rank=max(x["bond"] for x in prefix),
                rss_mib=m["high_water_mib"],
                observer_s=obs,
                channels=sum(x["final"] for x in b),
                instant_status=classify(a + b) if complete else "resource stop",
                physical_status=classify(a + b),
            )
        )
    consecutive = 0.0
    for x in spins:
        if x["error"] + x["delta"] >= 0.01:
            break
        consecutive = x["t"]
    worst = max(steps, key=lambda x: x["error"] + x["delta"])
    return ledger, dict(
        n=n,
        V=v,
        deadline=m["seconds"] if "seconds" in m else m["params"]["seconds"],
        A=calls[0]["measured_s"],
        B=spent,
        time=calls[0]["measured_s"] + spent,
        observer_s=obs,
        rss_mib=m["high_water_mib"],
        raw=max(x["error"] for x in steps),
        radius=worst["delta"] - old.GUARD,
        worst=worst["t"],
        phase=worst["phase"],
        upper=peak(steps),
        reached=spins[-1]["t"],
        a_verified_to=consecutive,
        verified_to=verified,
        layers=sum(x["channels"] == n // 2 for x in ledger),
        complete_crossing=verified == 1.2,
        spin_status=calls[0]["status"],
        bounds=classify(steps),
        work=max(q["work_rank"] for q in calls),
        rank=max(x["bond"] for x in steps),
    )


def audit(root=HERE / "data", partial=False):
    assert __debug__
    for key in ["policy.json", "frozen.sha256", "run.py"]:
        verify_blob(f"transition_tdvp/rank_controlled_siip/{key}")
    previous.freeze()
    validate.audit()
    spins = []
    inventory = dict(cross.cases())
    detail = []
    totals = []
    for case in GRID + [f"early_{n}" for n in extra.BUDGET]:
        isearly = case.startswith("early_")
        path = root / case if isearly else cross.folder(root, case)
        if partial and not (path / "run.json").exists():
            continue
        m = context(path)
        steps = read(path, "steps.csv.gz")
        calls = read(path, "calls.csv.gz")
        layers = read(path, "layers.csv")
        if isearly:
            n, v = int(case.split("_")[1]), 0.5
            validate_early(path, n, m, steps, calls, layers)
        else:
            opts = inventory[case]
            n, v = opts["n"], opts["V"]
            entries = cross_audit.provenance(path, "candidate", case, opts, early.ranked)
            row, _ = previous.physical(path, n, v, opts["mode"])
            assert entries["evolve"] == 1 and row["passed"] and row["budget"] == opts["seconds"]
            if opts["join_repeats"]:
                old.audit_probe(path, n, v, steps, True)
        posthoc = tighten(steps) if isearly and n == 17 else 0.0
        clocks, summary = compose(n, v, steps, calls, layers, m)
        summary["extra_observer_s"] = posthoc
        summary["total_observer_s"] = summary["observer_s"] + posthoc
        summary["prior_unscored_A_s"] = read(HERE, "unscored.csv")[0]["a_s"] if n == 13 else 0.0
        for x in steps:
            if x["phase"] == "A":
                spins.append(
                    dict(
                        n=n,
                        V=v,
                        t=x["t"],
                        spin_s=x.get("elapsed_s", 0.0),
                        error=x["error"],
                        radius=x["delta"] - old.GUARD,
                        lower=max(0, x["error"] - x["delta"]),
                        upper=x["error"] + x["delta"],
                        original_upper=x["error"] + x.get("original_delta", x["delta"]),
                        status=classify([x]),
                        bond=x["bond"],
                    )
                )
        if not isearly:
            assert abs(summary["time"] - row["time"]) < 1.0e-6 and summary["upper"] == row["upper"]
        detail.extend(clocks)
        totals.append(summary)
        print(
            case,
            summary["reached"],
            summary["verified_to"],
            round(summary["upper"], 7),
            round(summary["time"], 2),
        )
    for seed in (extra.SEED, holdout_v2.SEED):
        path = root / f"rotated_{seed}"
        if partial and not (path / "run.json").exists():
            continue
        held = context(path)
        assert (path / "adapter.sha256").read_text().strip() == cross.digest(Path(extra.__file__))
        if seed == holdout_v2.SEED:
            assert (path / "holdout.sha256").read_text().strip() == cross.digest(
                Path(holdout_v2.__file__)
            )
        opts = dict(seed=seed, seconds=180.0)
        # The A-only adapter calls cross.run directly, without the force collector.
        assert held["arm"] == "candidate" and held["case"] == path.name
        assert held["params"] == opts and held["driver"] == cross.digest(Path(cross.__file__))
        cross_audit.rotated(path, seed)
    c.save(HERE / "spins.csv", spins)
    c.save(HERE / "clocks.csv", detail)
    c.save(HERE / "summary.csv", totals)
    return detail, totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "data")
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    audit(args.root, args.partial)
