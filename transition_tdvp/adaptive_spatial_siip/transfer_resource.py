"""Exploratory resource test. Never replace or relabel a primary result."""

import argparse
import gzip
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from ..compact_siip import adaptive
from . import transfer_runs as runs
from .transfer_audit import audit_run, finite, grouped_summary, write
from .transfer_scale import grid

OUT = runs.OUT / "cap20"
SECONDS = 60.0
POLICY = adaptive.Policy(cap=20)


def primary(i):
    path = runs.OUT / f"scale_{i:02d}.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()))


def eligible(i):
    return not primary(i)["runs"][0]["info"]["complete"]


def sources(i):
    # Require exactly the corresponding primary input/solver, with only the
    # bond cap and per-call time budget changed.
    data = primary(i)
    assert data["policy"] == asdict(adaptive.Policy())
    actual = {
        f: hashlib.sha256((runs.HERE.parent / f).read_bytes()).hexdigest() for f in data["hashes"]
    }
    assert actual == data["hashes"]
    path = Path(__file__)
    actual[str(path.relative_to(runs.HERE.parent))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return actual


def run(i):
    assert eligible(i)
    case = grid()[i]
    digests = sources(i)
    with patch.object(runs, "budget", lambda case: SECONDS):
        info, rows = runs.candidate(case, POLICY)
    assert digests == sources(i)
    print(
        i,
        case.family,
        case.prep,
        info["status"],
        info["reached"],
        info["peak_upper"],
        info["initial_cut"],
        info["forces"],
        info["total_s"],
        flush=True,
    )
    data = dict(
        idx=i,
        group="cap20",
        case=asdict(case),
        policy=asdict(POLICY),
        hashes=digests,
        runs=[dict(info=info, rows=rows, rep=0)],
    )
    payload = json.dumps(data, default=runs.encoding, separators=(",", ":"), allow_nan=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"probe_{i:02d}.json.gz").write_bytes(gzip.compress(payload.encode(), mtime=0))


def audit():
    manifest = runs.predeclared()["scale"]
    assert manifest == json.loads((runs.OUT / "cases.json").read_text())["scale"]
    selected = [i for i in range(len(manifest)) if eligible(i)]
    files = {p.name for p in OUT.glob("*.json.gz")}
    assert files == {f"probe_{i:02d}.json.gz" for i in selected}
    results = []
    for i in selected:
        spec = dict(manifest[i], seconds=SECONDS)
        data = json.loads(gzip.decompress((OUT / f"probe_{i:02d}.json.gz").read_bytes()))
        finite(data)
        assert data["idx"] == i and data["group"] == "cap20"
        assert data["case"] == primary(i)["case"] == asdict(grid()[i])
        assert data["hashes"] == sources(i)
        assert data["policy"] == asdict(POLICY)
        (record,) = data["runs"]
        info = audit_run(spec, record)
        assert info["forces"] > 0 and info["sweep_calls"] > 0
        assert max(r["bond"] for r in record["rows"]) <= POLICY.cap
        row = record["rows"][0]
        supplied = primary(i)["runs"][0]["rows"][0]
        assert abs(row["submitted_error"] - supplied["submitted_error"]) < 1e-12
        assert abs(row["submitted_error"] - row["error"]) <= info["initial_cut"] + 2.0e-7
        info["records"] = record["rows"]
        results.append(grouped_summary(dict(group="cap20", id=i, **data["case"]), [info]))
    write(OUT / "comparison.csv", results)
    print(len(results), "exploratory controls,", sum(r["passed"] for r in results), "passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("indices", type=int, nargs="*")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if any(os.environ.get(k) != "1" for k in runs.THREADS):
        raise RuntimeError("single thread required")
    sys.addaudithook(runs.ban_archives)
    if args.audit:
        audit()
    else:
        for j in args.indices or range(len(grid())):
            if eligible(j):
                run(j)
