"""Post hoc longer wall-time probes on nearly completed, accurate prefixes."""

import argparse
import gzip
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import transfer_runs as runs
from .transfer_audit import audit_run, finite, grouped_summary, write
from .transfer_resource import POLICY, sources
from .transfer_scale import grid, scale_input

SECONDS = 150.0


def probe(out, i):
    return json.loads(gzip.decompress((out / "cap20" / f"probe_{i:02d}.json.gz").read_bytes()))


def eligible(data):
    """One common checkpoint remains. No observer enters the numerical run."""
    case = grid()[data["idx"]]
    a = data["runs"][0]["info"]
    return (
        a["status"] == "budget"
        and a["peak_upper"] < 0.01
        and sum(t > a["reached"] for t in case.clocks()) == 1
    )


def selected(out):
    seen = {}
    for path in sorted((out / "cap20").glob("probe_*.json.gz")):
        data = json.loads(gzip.decompress(path.read_bytes()))
        if not eligible(data):
            continue
        i = data["idx"]
        key = tuple(sorted((k, v) for k, v in data["case"].items() if k != "width"))
        if key in seen:
            a, ts, wa, _ = scale_input(grid()[seen[key]])
            b, us, wb, _ = scale_input(grid()[i])
            assert ts == us and all(np.array_equal(x, y) for x, y in zip([*a, *wa], [*b, *wb]))
        else:
            seen[key] = i
            yield i


def own_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run(i):
    case = grid()[i]
    digests = sources(i)
    with patch.object(runs, "budget", lambda case: SECONDS):
        info, rows = runs.candidate(case, POLICY)
    assert digests == sources(i)
    data = dict(
        idx=i,
        group="extended",
        case=asdict(case),
        policy=asdict(POLICY),
        hashes=digests,
        driver_sha=own_hash(),
        runs=[dict(info=info, rows=rows, rep=0)],
    )
    payload = json.dumps(data, default=runs.encoding, separators=(",", ":"), allow_nan=False)
    folder = runs.OUT / "extended"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"probe_{i:02d}.json.gz").write_bytes(gzip.compress(payload.encode(), mtime=0))
    print(
        i,
        case.family,
        case.prep,
        info["status"],
        info["reached"],
        info["peak_upper"],
        info["forces"],
        info["total_s"],
        flush=True,
    )


def audit(out):
    folder = out / "extended"
    expected = list(selected(out))
    assert {p.name for p in folder.glob("*.json.gz")} == {
        f"probe_{i:02d}.json.gz" for i in expected
    }
    manifest = runs.predeclared()["scale"]
    results = []
    for i in expected:
        original = probe(out, i)
        data = json.loads(gzip.decompress((folder / f"probe_{i:02d}.json.gz").read_bytes()))
        finite(data)
        assert data["idx"] == i and data["group"] == "extended"
        assert data["driver_sha"] == own_hash()
        for k in ("policy", "hashes", "case"):
            assert data[k] == original[k]
        (trial,) = data["runs"]
        info = audit_run(dict(manifest[i], seconds=SECONDS), trial)
        prefix = original["runs"][0]["rows"]
        for a, b in zip(prefix, trial["rows"]):
            assert a["t"] == b["t"] and a["bond"] == b["bond"]
            assert abs(a["error"] - b["error"]) < 1e-10
        assert all(row["bond"] <= POLICY.cap for row in trial["rows"])
        info["records"] = trial["rows"]
        results.append(grouped_summary(dict(group="extended", id=i, **data["case"]), [info]))
    if results:
        write(folder / "comparison.csv", results)
    print(len(results), "extended time probes,", sum(r["passed"] for r in results), "passes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("indices", nargs="*", type=int)
    args = p.parse_args()
    if any(os.environ.get(k) != "1" for k in runs.THREADS):
        raise RuntimeError("single thread required")
    sys.addaudithook(runs.ban_archives)
    for i in selected(runs.OUT):
        if not args.indices or i in args.indices:
            run(i)
