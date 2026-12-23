"""Recompute the joint decision from factor histories and fresh first attempts."""

import csv
import gzip
import json
import sys
from statistics import median
from unittest.mock import patch

from ..adaptive_support_bond_lift.audit import check_manifest
from . import mesh_audit, sketch
from .mesh import HERE, path, sha
from .isolated import audit as isolated
from .scramble import audit as scramble
from .trajectory import audit as connected


def geometry():
    """Count complete small-chain coordinates, and bound compact/embedded defects."""
    full = uses = mixes = 0
    bound = 0.0
    for i in range(18, 24):
        with gzip.open(path(i, "sweep")) as stream:
            run = json.load(stream)
        n = run["params"][0]
        for row in run["seq"]:
            q = row["meta"]
            # For H = I + Q(U-I)Q*, the two terms in H*H-I have
            # norms <= (1+e) [e + (1+sqrt(1+e))^2 e] < 6e for e < 1e-8.
            if q.get("composed"):
                h = 6 * q["steering"]
                g = 2 ** (q["width"] - row["d"]) * q["physical_defect"]
                defect = h + g + h * g
            else:
                defect = 6 * q["defect"]
            bound = max(bound, defect)
            if row["op"] == "mix":
                mixes += 1
                (selected,) = [z for z in q["queries"] if z["selected"]]
                if "projected" in selected["response"]:
                    uses += 1
                    full += selected["elements"] == 4**n
    assert bound < 1e-8
    return dict(mixes=mixes, uses=uses, full_coordinates=full, unitary_bound=bound)


def sensitivity():
    rows = []
    for i, f in sketch.CASES:
        source = sketch.path(i, f)
        with patch.object(mesh_audit, "path", lambda *args: source):
            row = mesh_audit.verify(i, "sweep")
        with gzip.open(source) as stream:
            run = json.load(stream)
        assert run["sketch"] == sha(sketch.__file__) and run["fraction"] == f
        assert row["moments"] > 0
        for z in run["seq"]:
            for query in z["meta"].get("queries", []):
                info = query["response"]
                if "projected" in info:
                    assert info["full"] == 2 ** query["w"] and info["tested"] == f * info["full"]
        rows.append(
            dict(n=row["n"], fraction=f, peak=row["peak"], passed=row["passed"], gates=row["gates"])
        )
    return rows


def paired(n, before, after, gains, losses, cost, regression, drop):
    assert 0 <= gains <= n - before and 0 <= losses <= before
    assert after == before + gains - losses
    ok = losses <= n * regression and after >= before - n * drop and 0 < cost <= 3
    return dict(
        n=n, previous=before, sweep=after, gains=gains, losses=losses, cost_ratio=cost, passed=ok
    )


def audit(write=False):
    if not __debug__:
        raise RuntimeError("Checks require Python assertions")
    for f in [
        HERE / "cold.sha256",
        HERE / "frozen.sha256",
        HERE.parent / "predictor_drift_lift/distribution.sha256",
    ]:
        check_manifest(f)
    a = isolated.audit()
    b = scramble.audit()
    c = connected.audit()
    gates, lookup = mesh_audit.audit()
    extra = sensitivity()
    spatial = geometry()
    group = a["groups"]
    main, changes = group["main"], a["paired"]["main"]
    prev, new = main["previous"], main["sweep"]
    pairs = dict(
        A=paired(
            new["n"],
            prev["pass"],
            new["pass"],
            changes["gains"],
            changes["losses"],
            new["total_s"] / prev["total_s"],
            0.03,
            0.02,
        ),
        B=paired(
            b["n"],
            b["joint"],
            b["sweep"],
            b["gains"],
            b["regressions"],
            b["cost_ratio"],
            0.05,
            0.05,
        ),
    )
    assert (a["cases"], new["n"], b["n"], c["count"]) == (902, 576, 240, 184)
    for label, delta in c["paired"].items():
        x, y = c["arms"][delta["before"]], c["arms"][label]
        pairs[label] = paired(
            c["count"],
            x["passed"],
            y["passed"],
            delta["gains"],
            delta["regressions"],
            delta["cost_ratio"],
            0.05,
            0 if label == "sweep_refined" else 0.05,
        )
    with (HERE / "trajectory/totals.csv").open() as stream:
        long = [
            r
            for r in csv.DictReader(stream)
            if r["arm"] == "sweep_refined" and float(r["V"]) in (0.5, 4)
        ]
    assert len(long) == 4 and {(int(r["n"]), float(r["V"])) for r in long} == {
        (n, v) for n in [5, 7] for v in (0.5, 4)
    }
    for row in long:
        assert float(row["spin_end_time"]) == 2
        if float(row["V"]) == 4:
            assert (
                abs(float(row["spin_peak"]) - lookup[2 if row["n"] == "7" else 24, "sweep"]["peak"])
                < 1e-8
            )
    held = {}
    for arm in ("previous", "sweep", "tiers"):
        rows = [lookup[i, arm] for i in range(18, 24)]
        held[arm] = dict(
            passed=sum(row["passed"] for row in rows),
            worst_peak=max(row["peak"] for row in rows),
            median_abs_cross=median(abs(row["cross"]) for row in rows),
            medians={
                key: median(r[key] for r in rows)
                for key in (
                    "peak",
                    "split",
                    "continuous",
                    "uncut",
                    "cross",
                    "rss_inc",
                    "seconds",
                    "gap",
                    "splitting",
                )
            },
            maxima={
                key: max(r[key] for r in rows)
                for key in (
                    "age",
                    "cache_age",
                    "reach",
                    "filter_bytes",
                    "cache_bytes",
                    "stored",
                    "temporary",
                    "scratch",
                    "rss",
                )
            },
        )
    assert spatial["uses"] == sum(lookup[i, "sweep"]["moments"] for i in range(18, 24))
    refined = c["arms"]["sweep_refined"]
    gates.update(
        paired=all(v["passed"] for v in pairs.values()),
        isolated=a["criteria"]["passed"],
        low=group["low_main"]["sweep"]["pass"] == group["low_main"]["sweep"]["n"] == 68,
        recovered=group["old_regressions"]["sweep"]["pass"]
        == group["old_regressions"]["sweep"]["n"]
        == 8,
        long_spins=refined["long_spin_passed"] == 4 and refined["worst_long_peak"] < 0.01,
    )
    out = dict(
        criteria=gates,
        passed=all(gates.values()),
        paired=pairs,
        refined=refined,
        transfer=held,
        geometry=spatial,
        sensitivity=extra,
    )
    report = json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n"
    f = HERE / "decision.json"
    if write:
        f.write_text(report)
    else:
        assert f.read_text() == report
    print("Causal sweep", gates, spatial)
    if not out["passed"]:
        raise SystemExit("Publication criteria failed")
    return out


if __name__ == "__main__":
    audit("--write" in sys.argv)
