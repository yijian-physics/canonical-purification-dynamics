"""Cold Test A. Rebuild and hash inputs before every first attempt."""

import sys, threading, os
from pathlib import Path
from time import perf_counter as now
from ...predictor_drift_lift.isolated import campaign as prev, audit as archive
from ...predictor_drift_lift.isolated.baseline import src, old, observe, base

HERE = Path(__file__).resolve().parent


def identity(arm):
    files = [Path(__file__), HERE / "PLAN.md", prev.HERE.parent / "distribution.sha256"]
    if arm == "sweep":
        files += [HERE.parent / "frozen.sha256", HERE.parent / "solver.py"]
    return [old.sha(f.read_bytes()) for f in files]


def run(folder, arm, shard, parts):
    assert __debug__ and arm in ("previous", "sweep", "ranked")
    assert all(
        os.environ[k] == "1"
        for k in (
            "VECLIB_MAXIMUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
        )
    )
    if arm == "sweep":
        from ..solver import Lift
    else:
        from ...predictor_drift_lift.solver import Lift
    threading.Thread(target=old.watchdog, daemon=True).start()
    source = identity(arm)
    records = archive.load()
    for i, (row, seed) in enumerate(prev.inventory()):
        if (i + i // 8) % parts != shard:
            continue
        f = folder / arm / f"{i}.json.gz"
        if f.exists():
            continue
        rec = records[i]
        assert i == rec["i"] and (row, seed) == (tuple(rec["row"]), rec["seed"])
        y, j, ops, cost, refs = src.prepare(row, seed)
        digest = src.digest(y)
        if digest != rec["digest"]:
            print("rejected", i, arm, shard, len(sys.argv) - 5, rec["digest"], digest, flush=True)
            raise SystemExit(1)
        if arm == "ranked":
            result = base.prev.run("ranked", y, j, ops)[:3]
        else:
            result = base.measure(lambda: Lift(len(y), y=y), y, j, ops)
        assert digest == src.digest(y)
        start = now()
        ref = src.Observer(row, j, ops, y, refs)
        metrics = observe(ref, result)
        data = dict(
            i=i,
            arm=arm,
            row=row,
            seed=seed,
            source=source,
            digest=digest,
            cost=cost,
            observer=now() - start,
            method=metrics,
            windows=ref.windows,
            margin=ref.margin,
            inputs=ref.inputs,
            rss=old.rss(),
            extra=len(sys.argv) - 5,
        )
        old.write(f, data)
        print(i, arm, metrics["status"], round(metrics["seconds"], 4), data["rss"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
