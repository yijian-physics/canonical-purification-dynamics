"""Feed the new lift the identical cold train and one physical map."""

import numpy as np
from .campaign import old, obs


def solve(y, j):
    from ..cold import Context as Lift

    t = old.tick()
    a = Lift(len(y), y=y)
    setup = old.tick() - t
    try:
        l, w, g, _ = a.step(old.Op("mix", j, 2, old.br.A))
    except (MemoryError, np.linalg.LinAlgError, ArithmeticError) as exc:
        elapsed = old.tick() - t
        report = dict(
            arm="sweep",
            cost=elapsed,
            setup_s=setup,
            backend="unitary",
            status=type(exc).__name__,
            reason=str(exc),
            failed=a.failed,
            bill=a.bill(),
        )
        assert old.digest(y) == old.digest(a.y.tensors) or obs.distance(obs.tt(y), a.y) < 1e-7
        return [(0.0, y)], None, report
    elapsed = old.tick() - t
    entry = a.history[-1]
    stats = dict(
        arm="sweep",
        cost=elapsed,
        setup_s=setup,
        backend="unitary",
        status="complete",
        left=l,
        w=w,
        r=entry["chosen_r"],
        query_lo=entry["off"],
        query_r=entry["r"],
        entry=entry,
        bill=a.bill(),
        residual=g.residual,
        split_rank=max(c.shape[-1] for c in a.y.tensors[l : l + w - 1]),
    )
    return [(0.0, y), (old.br.S, a.y.tensors)], g, stats


# The baseline runner is pinned by hash. Keep its data and scoring path while
# binding the second stage to the separately frozen cold solver.
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import argparse
import threading
import sys
import os
import subprocess
from . import campaign
from .campaign import HERE, JOBS
from ..cold import Context

base_identity = campaign.identity


def identity(stage):
    keys = base_identity("base")
    if stage == "sweep":
        for f in (Path(__file__), HERE.parent / "cold.py", HERE.parent / "cold.sha256"):
            keys[str(f.relative_to(HERE.parents[2]))] = sha256(f.read_bytes()).hexdigest()
    return keys


if __name__ == "__main__":
    assert __debug__ and all(
        os.environ.get(k) == "1"
        for k in [
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ]
    )
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--job", type=int)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--pack", action="store_true")
    args = p.parse_args()

    def dest(i):
        return old.destination("sweep", i, args.folder)

    if args.pack:
        old.write(
            HERE / "sweep.jsonl.gz", (row for i in range(len(JOBS)) for row in old.read(dest(i)))
        )
    elif args.job is not None:
        threading.Thread(target=old.watchdog, daemon=True).start()
        assert not dest(args.job).exists()
        with patch.object(campaign, "identity", identity):
            old.write(dest(args.job), campaign.launch(args.folder, "sweep", args.job))
    else:
        for i in range(len(JOBS)):
            if i % args.parts == args.shard and not dest(i).exists():
                subprocess.run(
                    [sys.executable, "-Bu", "-m", __spec__.name, str(args.folder), "--job", str(i)],
                    check=True,
                )
