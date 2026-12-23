"""Replay the same unitary sequence on a dense untruncated observer state."""

from pathlib import Path
import threading
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn
from . import campaign as sim
from .audit import read, near
from .corners import FOLDER, CASES


def act(x, n, left, w, g):
    # Outside the solver, both gates only act on paired rows.
    rows = sim.unfold(x, n, left, w)
    z = g.act(rows[None])[0]
    paired = z.reshape(4**w, 4**left, -1).transpose(1, 0, 2)
    return tn.to_matrix(paired.reshape(-1), n)


def replay(m, folder):
    start = perf_counter()
    n, v, t, ps, meshes = CASES[0]
    dt = meshes[m - 1]
    sim.identity()
    run = sim.local.Adaptive(n)
    recorded = read(folder / str(m) / "0-lift" / "steps.csv.gz")
    hist = iter([s for s in recorded if s["phase"] == "A" and s["op"] != "A"])
    # These observer variables never enter a call to run.step.
    a = x = raw = sim.ref.rho(n, v, 0.0)
    rows = []
    discarded = 0.0
    for time, h, anchor in sim.lift.grid([t], dt):
        for k, op in enumerate(sim.lift.strang(n, v, h)):
            left, w, gate, cut = run.step(op)
            r = next(hist)
            assert (int(r["left"]), int(r["w"]), int(r["idx"])) == (left, w, k)
            near(r["cut"], cut)
            a = sim.exact_op(a, op)
            x = sim.ref.root(a) if op.kind == "mix" else sim.exact_op(x, op)
            raw = act(raw, n, left, w, gate)
            compressed = sim.matrix(run.y.tensors)
            discarded += run.history[-1]["displacement"]
            signed = np.linalg.norm(compressed - x)
            near(signed, r["error"], 1e-8)
            gap = np.linalg.norm(compressed - raw)
            assert gap < discarded + 1e-8
            rows.append(
                dict(
                    t=time,
                    idx=k,
                    op=op.kind,
                    history=signed,
                    uncut=np.linalg.norm(raw - x),
                    gap=gap,
                    drift=abs(np.linalg.norm(raw) - 1),
                    displacement_sum=discarded,
                )
            )
    assert next(hist, None) is None
    target = sim.ref.root(sim.ref.rho(n, v, t))
    rows[-1].update(
        uncut_unsplit=np.linalg.norm(raw - target),
        seconds=perf_counter() - start,
        observer_hash=sim.sha(Path(__file__).read_bytes()),
        rss=sim.rss(),
    )
    sim.save(folder / str(m) / "0-lift" / "uncut.csv.gz", rows)


def audit(folder):
    result = []
    for m, h in enumerate(CASES[0][-1], 1):
        path = folder / str(m) / "0-lift"
        steps = [x for x in read(path / "steps.csv.gz") if x["phase"] == "A" and x["op"] != "A"]
        rows = read(path / "uncut.csv.gz")
        assert len(rows) == len(steps)
        assert (
            rows[-1]["observer_hash"] == sim.sha(Path(__file__).read_bytes())
            and float(rows[-1]["rss"]) < 2048
        )
        total = 0.0
        for r, s in zip(rows, steps):
            assert (r["t"], r["op"], r["idx"]) == (s["t"], s["op"], s["idx"])
            total += float(s["displacement"])
            near(r["history"], s["error"], 1e-8)
            near(r["displacement_sum"], total, 1e-8)
            assert (
                abs(float(r["history"]) - float(r["uncut"]))
                <= float(r["gap"]) + 1e-8
                <= total + 2e-8
            )
            assert float(r["drift"]) < 1e-8
        dissipative = [s for s in steps if s["op"] == "mix"]
        result.append(
            dict(
                ceiling=h,
                gates=len(rows),
                mixes=len(dissipative),
                **{
                    key: max(float(r[key]) for r in dissipative)
                    for key in ("loss4", "loss", "best", "refit", "actual")
                },
                **{
                    key: max(float(r[key]) for r in rows)
                    for key in ("history", "uncut", "gap", "drift")
                },
                displacement_sum=total,
                uncut_unsplit=rows[-1]["uncut_unsplit"],
                observer_s=rows[-1]["seconds"],
            )
        )
    sim.save(folder / "uncut.csv", result)
    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=FOLDER)
    args = p.parse_args()
    threading.Thread(target=sim.watchdog, daemon=True).start()
    for m in range(1, 5):
        replay(m, args.out)
    audit(args.out)
