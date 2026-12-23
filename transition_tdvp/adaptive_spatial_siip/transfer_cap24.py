"""Post hoc resource rung for complete cap-20 failures only at the last time."""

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
from .transfer_scale import grid, scale_input

POLICY = adaptive.Policy(cap=24)
SECONDS = 180.0
OUT = runs.OUT / "cap24"


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def signatures():
    files = [Path(__file__), Path(adaptive.__file__)]
    files += [runs.HERE / f"transfer{s}.py" for s in ("", "_runs", "_scale")]
    return {
        str(p.relative_to(runs.HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }


def selected():
    """Deduplicate using physical input and generator bytes and the exact clocks."""
    jobs = {}
    for sub in ("cap20", "extended"):
        for path in sorted((runs.OUT / sub).glob("probe_*.json.gz")):
            d = load(path)
            r = d["runs"][0]
            rows = r["rows"]
            i = d["idx"]
            case = grid()[i]
            assert d["policy"] == {**asdict(POLICY), "cap": 20}
            if (
                not r["info"]["complete"]
                or rows[-1]["t"] != case.end
                or rows[-1]["upper"] < 0.01
                or any(x["upper"] >= 0.01 for x in rows[:-1])
            ):
                continue
            y, times, g, _ = scale_input(case)
            digest = hashlib.sha256(json.dumps(times).encode())
            for core in [*y, *g]:
                digest.update(str((core.shape, core.dtype)).encode())
                digest.update(core.tobytes())
            jobs.setdefault(digest.hexdigest(), []).append(i)
    return {min(ids): sorted(set(ids)) for ids in jobs.values()}


def run(i, ids):
    digest = signatures()
    case = grid()[i]
    with patch.object(runs, "budget", lambda _: SECONDS):
        info, rows = runs.candidate(case, POLICY)
    assert signatures() == digest
    data = dict(
        idx=i,
        group="cap24",
        selected_ids=ids,
        case=asdict(case),
        policy=asdict(POLICY),
        hashes=digest,
        runs=[dict(info=info, rows=rows, rep=0)],
    )
    OUT.mkdir(exist_ok=True)
    payload = json.dumps(data, default=runs.encoding, separators=(",", ":"), allow_nan=False)
    (OUT / f"probe_{i:02d}.json.gz").write_bytes(gzip.compress(payload.encode(), mtime=0))
    print(i, ids, info["status"], info["peak_upper"], info["reached"], info["total_s"], flush=True)


def audit(jobs):
    paths = {p.name for p in OUT.glob("*.json.gz")}
    assert paths == {f"probe_{i:02d}.json.gz" for i in jobs}
    manifest = runs.predeclared()["scale"]
    results = []
    for i, ids in jobs.items():
        d = load(OUT / f"probe_{i:02d}.json.gz")
        finite(d)
        assert d["idx"] == i and d["selected_ids"] == ids and d["group"] == "cap24"
        assert d["policy"] == asdict(POLICY) and d["hashes"] == signatures()
        assert d["case"] == asdict(grid()[i])
        (record,) = d["runs"]
        info = audit_run(dict(manifest[i], seconds=SECONDS), record)
        assert info["sweep_calls"] > 0 and info["forces"] > 0
        assert all(r["bond"] <= 24 for r in record["rows"])
        for j in ids:
            primary = load(runs.OUT / f"scale_{j:02d}.json.gz")
            assert (
                abs(
                    record["rows"][0]["submitted_error"]
                    - primary["runs"][0]["rows"][0]["submitted_error"]
                )
                < 1e-12
            )
        info["records"] = record["rows"]
        results.append(grouped_summary(dict(group="cap24", id=i, **d["case"]), [info]))
    if results:
        write(OUT / "comparison.csv", results)
    print(len(results), "cap24 probes,", sum(r["passed"] for r in results), "passes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    sys.addaudithook(runs.ban_archives)
    jobs = selected()
    if not args.audit:
        if any(os.environ.get(v) != "1" for v in runs.THREADS):
            raise RuntimeError("single thread required")
        print("Selected", jobs, flush=True)
        for i, ids in jobs.items():
            run(i, ids)
    audit(jobs)
