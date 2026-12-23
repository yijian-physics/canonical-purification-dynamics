"""Recompute all decisions from fresh traces. Run with assertions enabled."""

import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPECS = HERE.parent / "adaptive_spatial_siip" / "transfer_data" / "cases.json"


def forbid_archives(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    p = Path(os.fsdecode(args[0]))
    if p.suffix.lower() in (
        ".json",
        ".csv",
        ".gz",
        ".npz",
        ".npy",
        ".pkl",
        ".dat",
        ".tsv",
        ".h5",
        ".parquet",
    ):
        p = p.resolve()
        if p.is_relative_to(ROOT) and not p.is_relative_to(HERE) and p != SPECS:
            raise AssertionError(f"Archive access {p}")


def verify():
    if not __debug__:
        raise RuntimeError("enable assertions")
    sys.addaudithook(forbid_archives)
    from . import (
        trial_audit,
        diagnose,
        prefix,
        more_b,
        cold_prefix,
        followup,
        transfer_audit,
        cross_audit,
        cross_breakdown,
        stream_bench,
        stream_profile,
    )
    from .legacy import audit as legacy
    from ..compact_siip import scaling
    from .trials import BASE

    env = json.loads((HERE / "environment.json").read_text())
    assert env["base"] == BASE and env["policy"] == vars(scaling.Policy())
    assert env["seed_rotated"] == [7241, 197863] and env["seed_legacy"] == 0
    for line in (HERE / "frozen.sha256").read_text().splitlines():
        h, name = line.split()
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == h
        if Path(name).stem not in ("scaling", "stream", "subspace"):
            assert (
                subprocess.check_output(["git", "show", BASE + ":" + name], cwd=ROOT)
                == (ROOT / name).read_bytes()
            )
    stream_bench.audit(HERE / "stream_data")
    stream_profile.replay(HERE / "stream_profiles", False)
    diagnose.audit()
    rows = transfer_audit.audit(rescore=True)
    good = [r for r in rows if r["method"] == "candidate" and r["passed"]]
    assert len([r for r in good if r["group"] == "direct"]) == 6
    assert {r["id"] for r in good if r["group"] == "scale"} == transfer_audit.REVIEWED_PASSES | {
        0,
        2,
    }
    assert len({r["input_hash"] for r in good}) == len(good)
    # On a faster machine the primary baseline may need no time extensions.
    # The transfer audit above has already required the exact retry inventory.
    needs_retry = any(
        r["status"] == "budget" and (r["reviewed_pass"] or r["method"] == "base")
        for r in rows
    )
    repeats = prefix.read(HERE / "transfer_data/twice/comparison.csv") if needs_retry else []
    before = {r["id"]: r for r in rows if r["method"] == "base" and r["group"] == "scale"}
    for row in repeats:
        if row["method"] == "base" and row["group"] == "scale":
            before[int(row["id"])] = row
    assert {
        i for i, r in before.items() if r["status"] == "complete"
    } == transfer_audit.REVIEWED_PASSES
    assert sum(r["status"] == "source workspace limit" for r in before.values()) == 13
    trial_audit.audit()
    followup.audit()
    compat = legacy.verify()
    assert len(compat) == 41 and sum(r["status"] == "pass" for r in compat) == 39
    assert sum(r["endpoints"] for r in compat if r["status"] == "pass") == 1215
    assert all(r["max_difference"] == 0 for r in compat)
    assert (HERE / "cross_base" / "extended").is_dir()
    cross_audit.audit_static()
    for arm, path in (("baseline", "cross_base"), ("candidate", "cross_candidate")):
        measurements = cross_audit.audit(arm, HERE / path, extended=True)
        assert len(measurements) == 18
        for item in measurements:
            if item["mode"] != "stress":
                assert item["passed"] == "True" and item["upper"] < 0.01
            else:
                assert item["passed"] == "False"
    cross_breakdown.main(True)
    prefix.audit()
    more_b.audit()
    cold_prefix.audit()
    print(
        "Source hashes, transfer inventory, clocks, guards, bridges, paired repeats and legacy counters passed."
    )


if __name__ == "__main__":
    verify()
