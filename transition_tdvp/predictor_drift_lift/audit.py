"""Verify frozen inputs and derive the preregistered release decision from first attempts."""

import gzip
import json
import sys
from ..adaptive_support_bond_lift.audit import check_manifest
from .mesh import HERE, sha
from . import legacy, linear_check, mesh_audit
from .isolated import audit as isolated
from .trajectory import audit as connected
from .scramble import audit as scramble, analysis

PIN = "bdba184a090667b009d885fed542fe3072b18505"
ARMS = ("adaptive", "joint", "ranked")


def reproduce():
    original = HERE.parent / "adaptive_support_bond_lift"
    check_manifest(original / "distribution.sha256")
    check_manifest(HERE / "frozen.sha256")
    with gzip.open(HERE / "reproduction/interiors.json.gz") as f:
        rows = json.load(f)
    reference = json.loads((original / "interior.json").read_text())
    assert len(rows) == len(reference) == 12
    keys = ("best", "train", "outside", "delta", "pre")
    for a, b in zip(rows, reference):
        assert a["row"] == b["row"] and a["sha"] == b["sha"]
        assert all(abs(a[k] - b[k]) < 1e-9 for k in keys)
        assert a["oracle_defect"] < 1e-8 and a["rss"] < 2048
        assert a["pre"] > 0.01 and a["outside"] > 0.01
    assert sum(a["best"] + 2e-6 < 0.01 for a in rows) == 9
    return {k: [min(a[k] for a in rows), max(a[k] for a in rows)] for k in keys}


def coverage(n, gains, regressions, ratio, loss_limit, drop_limit):
    return (
        100 * regressions <= loss_limit * n
        and 100 * (regressions - gains) <= drop_limit * n
        and 0 < ratio <= 3
    )


def audit(write=False):
    if not __debug__:
        raise RuntimeError("Enable assertions to audit this distribution")
    interiors = reproduce()
    legacy.audit()
    a = isolated.audit()
    linear_check.check()
    c = connected.decision(connected.audit())
    b = scramble.audit()
    assert analysis.build()[2]["release"] == b
    m = mesh_audit.audit()
    g = a["groups"]
    inventory = {
        key: [g[key][k]["pass"] for k in ARMS]
        for key in (
            "main",
            "low_main",
            "high",
            "fresh",
            "holdout",
            "eligible",
            "field",
            "rotation1",
            "rotation2",
            "transient",
            "join",
        )
    }
    inventory.update(connected=[c["arms"][k]["passed"] for k in ARMS], B=[b[k] for k in ARMS])
    cost = dict(
        main=g["main"]["joint"]["total_s"] / g["main"]["adaptive"]["total_s"],
        connected=c["cost_ratio"],
        B=b["seconds"]["joint"] / b["seconds"]["adaptive"],
    )
    pairs = a["paired"]
    first = pairs["main"]
    eligible = {k: pairs[k]["pre"] for k in ("fixed_eligible", "eligible")}
    fixed, auto = eligible.values()
    assert fixed["n"] == auto["n"] == g["eligible"]["joint"]["n"]
    assert all(pairs[k]["both_on_time"] == fixed["n"] for k in eligible)
    checks = dict(
        isolated=a["criteria"]["passed"]
        and g["main"]["joint"]["n"] == 576
        and coverage(576, first["gains"], first["losses"], cost["main"], 3, 2),
        low=inventory["low_main"] == [68, 68, 68],
        transfer=fixed["n"] >= 24
        and fixed["ratio"][1] <= 0.95
        and 3 * fixed["better"] >= 2 * fixed["n"]
        and auto["ratio"][1] < 1,
        connected=c["passed"]
        and c["count"] == 184
        and coverage(184, c["gains"], c["regressions"], cost["connected"], 5, 5),
        scramble=b["gate"]
        and b["n"] == 240
        and coverage(240, b["gains"], b["regressions"], cost["B"], 5, 5),
        accumulation=m["passed"] and m["criteria"]["baseline"] and m["criteria"]["peak"],
        feedback=m["criteria"]["feedback"],
    )
    report = dict(
        base=PIN,
        freeze=sha(HERE / "frozen.sha256"),
        arms=ARMS,
        inventories=inventory,
        reproduction=interiors,
        cost_ratios=cost,
        paired_gains_losses=dict(
            main=[first["gains"], first["losses"]],
            connected=[c["gains"], c["regressions"]],
            B=[b["gains"], b["regressions"]],
        ),
        eligible=eligible,
        heldout_split={
            key: {k: m[key][k]["split"] for k in ("adaptive", "predict")}
            for key in ("fixed", "auto")
        },
        criteria=checks,
        passes_numeric_gates=all(checks.values()),
    )
    output = json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
    file = HERE / "decision.json"
    if write:
        file.write_text(output)
    else:
        assert file.read_text() == output
    print("Coverage", inventory)
    print("Release criteria", checks)
    return report


if __name__ == "__main__":
    if not audit("--write" in sys.argv)["passes_numeric_gates"]:
        raise SystemExit("Release gates failed")
