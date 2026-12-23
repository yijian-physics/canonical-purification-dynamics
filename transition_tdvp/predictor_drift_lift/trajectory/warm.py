"""Secondary transfer diagnostic. Match imperfect inputs before an entire bath and probe."""

import argparse, gzip, json, os, threading
from pathlib import Path
from time import perf_counter as now
from unittest.mock import patch
from collections import Counter
import numpy as np
from . import campaign as c, audit as a

ARMS = ("adaptive", "predict", "drift", "joint", "none", "instant")
TIMES = (0.2, 0.5, 1.0, 2.0)
PATH = c.ROOT / "warm.jsonl.gz"


def run(cache):
    i = c.CONTROL_CASE
    n, v = c.CASES[i]
    assert (n, v) == (7, 4.0)
    with (
        patch.object(c.sim, "create", c.create),
        patch.object(c.sim, "lift_step", c.published.lift_step),
    ):
        for producer in c.BASE:
            history = a.read(c.OUT, i, producer, "own")
            for t in TIMES:
                slot, branch = next(
                    (idx, b)
                    for idx, b in enumerate(history["branches"])
                    if b["t"] == t and b["p"] == 0.0
                )
                with np.load(cache / f"{i}-{producer}" / f"{slot}.npz") as f:
                    raw = [f[f"arr_{k}"] for k in range(n)]
                digest = c.sim.digest(raw)
                assert digest == branch["digest"]
                for arm in ARMS:
                    start = now()
                    state = c.create(n, arm, raw)
                    setup = now() - start
                    move = now()
                    conversion = np.linalg.norm(c.sim.matrix(state.y.tensors) - c.sim.matrix(raw))
                    move = now() - move
                    rows, z, bt, status, y = c.sim.layer(n, v, arm, t, 0.3, state)
                    assert status == "complete"
                    probe = c.sim.probe(n, v, t, 0.3, arm, z, warm=y)
                    assert c.sim.digest(raw) == digest
                    yield dict(
                        i=i,
                        producer=producer,
                        arm=arm,
                        t=t,
                        p=0.3,
                        spin_digest=digest,
                        spin_error=branch["B"][-1]["error"],
                        conversion=conversion,
                        observer_setup=move,
                        setup=setup,
                        B=rows,
                        bt=bt,
                        digest=c.sim.digest(z),
                        probe=probe,
                        wall=now() - start,
                        rss=c.sim.rss(),
                        source=c.sha(Path(__file__).read_bytes()),
                        identity=c.identity(True),
                    )


def audit(path=PATH):
    rows = list(map(json.loads, gzip.open(path, "rt")))
    assert [(r["producer"], r["t"], r["arm"]) for r in rows] == [
        (p, t, m) for p in c.BASE for t in TIMES for m in ARMS
    ]
    out = []
    for producer in c.BASE:
        prep = a.read(c.OUT, c.CONTROL_CASE, producer, "own")
        for r in rows:
            if r["producer"] != producer:
                continue
            branch = next(b for b in prep["branches"] if b["t"] == r["t"] and b["p"] == 0.0)
            assert r["source"] == c.sha(Path(__file__).read_bytes()) and r[
                "identity"
            ] == c.identity(True)
            assert r["i"] == c.CONTROL_CASE and r["p"] == 0.3
            assert branch["digest"] == r["spin_digest"]
            assert branch["B"][-1]["error"] == r["spin_error"] and r["conversion"] < 1e-8
            assert 0 < r["rss"] < 2048
            p = r["probe"]
            a.legacy.bath(r, 7, "joint")
            a.legacy.probe(p, r, 7, "joint", True)
            steps = r["B"] + p["P"]
            a.feedback_path([x for x in steps if "defect" in x], r["arm"], 7)
            peak = max([r["spin_error"]] + [x["error"] for x in steps]) + a.GUARD + r["conversion"]
            last = p["P"][-1]
            passed = (
                peak < a.LIMIT
                and r["bt"] + r["setup"] <= 30
                and p["time"] <= 12
                and p["status"] == "complete"
            )
            cost = r["bt"] + r["setup"] + p["time"]
            obs = sum(x["observer_s"] for x in steps) + r["observer_setup"]
            assert cost + obs <= r["wall"] + 1e-6
            out.append(
                dict(
                    producer=producer,
                    arm=r["arm"],
                    t=r["t"],
                    p=r["p"],
                    incoming=r["spin_error"],
                    peak=peak,
                    passed=passed,
                    final=last["error"],
                    incremental=last["incremental"],
                    seconds=cost,
                    observer=obs,
                    wall=r["wall"],
                    rss=r["rss"],
                )
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.cache:
        assert not PATH.exists()
        assert all(
            os.environ[k] == "1"
            for k in [
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            ]
        )
        threading.Thread(target=c.watchdog, daemon=True).start()
        with gzip.open(PATH, "wt") as f:
            for r in run(args.cache):
                print(
                    json.dumps(r, default=c.sim.output, allow_nan=False, separators=(",", ":")),
                    file=f,
                )
    data = audit()
    if args.cache:
        a.save(c.ROOT / "warm.csv", data)
    print("Matched warm controls", Counter((r["producer"], r["arm"]) for r in data if r["passed"]))
