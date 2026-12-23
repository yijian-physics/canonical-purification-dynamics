"""Audit fresh records under an input barrier. Run as a module from repo root."""

import hashlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def reject_old_data(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    filename = Path(os.fsdecode(args[0]))
    if filename.suffix.lower() not in {
        ".csv",
        ".gz",
        ".json",
        ".jsonl",
        ".npz",
        ".npy",
        ".pkl",
        ".dat",
        ".tsv",
        ".h5",
        ".parquet",
    }:
        return
    path = filename.resolve()
    if ROOT in path.parents and HERE not in path.parents:
        raise RuntimeError(f"Input outside the new study: {path}")


def audit():
    if not __debug__:
        raise RuntimeError("Assertions required")
    sys.addaudithook(reject_old_data)
    for line in (HERE / "solver-release.sha256").read_text().splitlines():
        digest, path = line.split()
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
    from . import (
        accuracy_audit,
        crossing_audit,
        diagnostic_audit,
        filter_check,
        rank_check,
        sources,
        transfer_audit,
        transfer_long,
        transfer_cap24,
    )
    from .legacy import audit as legacy

    sources.check()
    diagnostic_audit.audit()
    accuracy_audit.audit()
    filter_check.audit()
    runs, joins, paired = crossing_audit.audit()
    assert len(runs) == 24 and len(joins) == 192 and len(paired) == 18
    rank_check.audit()
    primary = transfer_audit.audit(transfer_audit.OUT, ["direct", "scale"])
    required = [r for r in primary if r["group"] == "direct" and r["solver"] == "spatial"]
    assert len(required) == 6 and all(r["passed"] for r in required)
    transfer_audit.audit_resources(transfer_audit.OUT, primary)
    transfer_long.audit(transfer_audit.OUT)
    transfer_cap24.audit(transfer_cap24.selected())
    legacy.verify()
    print("Fresh-output audits passed")


if __name__ == "__main__":
    audit()
