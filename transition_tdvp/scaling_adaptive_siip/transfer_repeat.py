"""Repeat one comparison at twice the wall budget after an observed timeout.

Run by filename in an isolated interpreter, with the same checkout arguments as
transfer.py. Both methods must be re-run from their initial states.
"""

import argparse
import gzip
import json
import sys
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    import transfer as driver

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("base", "candidate"))
    p.add_argument("--checkout", type=Path, default=driver.HERE.parents[1])
    p.add_argument("--out", type=Path, default=driver.HERE / "transfer_data")
    p.add_argument("--group", choices=("direct", "scale"), required=True)
    p.add_argument("--index", type=int, required=True)
    args = p.parse_args()
    name = f"{args.group}_{args.index:02d}.json.gz"
    reviewed = args.group == "direct" or args.index in (1, 3, 5, 6, 7, 8, 9, 10, 12)
    assert any(
        path.exists()
        and json.loads(gzip.decompress(path.read_bytes()))["info"]["status"] == "budget"
        for path in (
            args.out / m / name for m in (("base", "candidate") if reviewed else ("base",))
        )
    )
    args.out = args.out / "twice"
    sys.path[0] = str(args.checkout.resolve())
    from transition_tdvp.adaptive_spatial_siip import transfer_runs

    original = transfer_runs.budget
    with patch.object(transfer_runs, "budget", lambda case: 2.0 * original(case)):
        driver.run_one(args)
    path = args.out / args.method / name
    payload = json.loads(gzip.decompress(path.read_bytes()))
    payload["repeat_driver"] = driver.digest(Path(__file__))
    path.write_bytes(
        gzip.compress(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
    )
