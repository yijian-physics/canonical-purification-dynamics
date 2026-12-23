"""Recompute all release gates from submitted measurements with assertions enabled."""

from collections import defaultdict
import json, threading
import numpy as np
from . import drift as d, spin_audit, polar, rotations
from .isolated import audit as a
from .trajectory import audit as path, revision
from .scramble import audit as b


def checksums(relative):
    base = d.HERE.parents[1]
    lines = (d.HERE / relative).read_text().splitlines()
    for s in lines:
        h, k = s.split()
        assert d.sha(base / k) == h, k


def witnesses():
    r = json.loads((d.HERE / "baseline.json").read_text())
    assert len(r["low"]) == 68 and sum(x["n"] == 5 and x["window"] == 4 for x in r["low"]) == 48
    assert [sum(x[k] + 2e-6 < 0.01 for x in r["low"]) for k in ["d", "v2", "ranked"]] == [68, 7, 68]
    for q in r["span"]:
        assert q["rank"] == 8 * (1 + q["d"])
        assert abs(q["missing"] ** 2 + q["active"] ** 2 - q["error"] ** 2) < 1.0e-10
        assert q["error"] < 1e-7 if q["d"] else abs(q["error"] - 0.115352931) < 1e-8
    z = r["drift"]
    assert z["mixes"] == 320 and z["loss"] < 8.22e-5
    series = spin_audit.read(0, "v2", 0)["sequence"]
    for a1, b1 in [("final", "uncut"), ("rss_error", "rss_error")]:
        spin_audit.near(z[a1], series[-1][b1])
    spin_audit.near(z["largest"], max(x["inc"] for x in series))
    pp = json.loads((d.HERE / "polar.json").read_text())
    assert len(pp) == 36
    for old, obs in zip(pp, polar.records()):
        assert old["case"] == obs["case"] and old["defect"] < 1e-8
        for k in ("overlap", "formula", "polar", "combined", "optimum"):
            spin_audit.near(old[k], obs[k], 1.0e-7)
        if old["case"] == "bridge":
            assert old["formula"] < 1e-8 and old["orthogonality"] < 1e-9
            if old["shift"] == 0:
                spin_audit.near(old["polar"], old["optimum"], 1e-8)
        if old["minimum"] < -0.01:
            assert abs(old["overlap"]) < 1e-10 and old["polar"] > 0.07


def test_b():
    rows, _ = b.audit()
    stats = defaultdict(list)
    times = defaultdict(list)
    for k, r in rows.items():
        points = {m["arm"]: m for m in r["arms"]}
        a1, a2, a3 = [points[arm]["decision"] == "pass" for arm in ("v2", "combined", "ranked")]
        stats[r["group"]].append((a1, a2, a3))
        assert points["combined"]["decision"] != "budget"
        times[r["n"]].append(points["combined"]["cost"])
    assert len(stats["primary"]) == 240
    old, new, ranked = np.array(stats["primary"]).T
    losses = int(sum(old & ~new))
    medians = {n: np.median(x) for n, x in times.items()}
    return dict(
        primary=[int(sum(x)) for x in (old, new, ranked)],
        regressions=losses,
        medians=medians,
        met=bool(max(medians.values()) < 1 and losses <= 0.05 * 240 and sum(new) >= sum(old)),
    )


def audit():
    assert __debug__
    for f in [
        "frozen.sha256",
        "revision.sha256",
        "../cmi_loss_complexity/frozen.sha256",
        "../adaptive_local_lift/frozen.sha256",
        "../adaptive_local_lift/revision.sha256",
    ]:
        checksums(f)
    witnesses()
    iso = a.audit()
    first = path.decision(path.audit(write=False))
    second = path.decision(revision.audit(write=False))
    drift = spin_audit.audit(write=False)
    rotations2 = rotations.audit()
    testb = test_b()
    results = dict(
        A=iso["main"]["passed"],
        A_criteria=iso["criteria"],
        A_connected=second["arms"],
        first_connected=first["arms"]["combined"],
        B=testb,
        rotations2=rotations2,
        spin=drift["2"],
        first_spin=drift["1"],
    )
    results["release"] = all(
        [
            all(iso["criteria"].values()),
            second["passed"],
            drift["2"]["met"],
            rotations2["met"],
            testb["met"],
        ]
    )
    assert results["release"], results
    print("Release checks passed", testb, rotations2, "spin", drift["2"]["peak_ratio"])
    return results


if __name__ == "__main__":
    threading.Thread(target=d.m.watchdog, daemon=True).start()
    grades = audit()
    (d.HERE / "decision.json").write_text(
        json.dumps(grades, indent=2, default=lambda x: x.item()) + "\n"
    )
