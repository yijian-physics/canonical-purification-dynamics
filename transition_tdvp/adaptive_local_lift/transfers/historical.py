"""Separate matched replay of the published polarized, dephased S120 quench."""

import argparse
from dataclasses import asdict
import gzip, json, os, sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from ...adaptive_spatial_siip.transfer_scale import Case
from ...compact_siip import ranked
from ...local_lift_comparison.spin import clocks, initial
from ...scaling_adaptive_siip.transfer import measured
from . import run

tr = run.tr
CASE = Case("S120", 10, "polarized", 0.0, 8.0, 1.0)


def supply(c):
    start = perf_counter()
    y = initial(c.n).tensors
    prepare = perf_counter() - start
    # Use only the published common time mesh, with no trajectory information.
    times, _ = clocks(c.n, c.gamma, c.end, 1, 8.0)
    start = perf_counter()
    g = run.transfer.physical_generator(c.family, c.n, c.gamma)
    return (
        y,
        times,
        g,
        dict(
            prepare_s=prepare,
            conversion_s=0.0,
            generator_s=perf_counter() - start,
            observer_s=0.0,
            conversion_error=0.0,
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=("old4", "new", "ranked", "old"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    assert all(os.environ[k] == "1" for k in tr.THREADS)
    sys.addaudithook(tr.ban_archives)
    with patch.object(tr, "grid", lambda: [CASE]), patch.object(tr, "scale_input", supply):
        if a.method == "ranked":
            policy = ranked.Policy()
            record = measured(tr, ranked, CASE, policy)
            record.update(
                policy=asdict(policy), method=a.method, clocks=supply(CASE)[1], case=asdict(CASE)
            )
        else:
            record = run.simulate("historical", 0, a.method)
    modules = [
        Path(m.__file__).resolve()
        for m in tuple(sys.modules.values())
        if getattr(m, "__file__", None) and m.__file__.endswith(".py")
    ]
    record["hashes"] = {
        str(p.relative_to(run.ROOT)): run.digest(p) for p in modules if p.is_relative_to(run.ROOT)
    }
    record["hashes"]["local_cp_large/procrustes.py"] = run.digest(
        run.ROOT / "local_cp_large/procrustes.py"
    )
    out = a.out / a.method
    out.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(record, default=tr.encoding, separators=(",", ":"), allow_nan=False)
    with (out / "historical_00.json.gz").open("xb") as f:
        f.write(gzip.compress(blob.encode(), mtime=0))
    if a.method == "ranked":
        s = record["info"]
        print(a.method, s["status"], s["peak_upper"], s["reached"], s["total_s"])
    else:
        print(
            a.method,
            record["status"],
            max(r["upper"] for r in record["check"]),
            max(r["upper"] for r in record["prefix"]),
            record["total"],
        )


if __name__ == "__main__":
    main()
