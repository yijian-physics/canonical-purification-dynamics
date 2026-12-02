"""Run vacuum/opening/physical tangent controls and score the frozen snapshots afterwards."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .control import FiniteDynamics
from .observers import score

OUT = Path(__file__).parent / "results" / "control"
GRID = (
    0.0,
    1 / 1024,
    0.002,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    4.0,
    8.0,
    16.0,
    32.0,
)


def run(
    model,
    n,
    cap,
    tmax,
    mesh=0.1,
    opening=1 / 1024,
    cutoff=1e-8,
    budget=110,
    scheme="midpoint",
):
    if tmax <= opening or mesh <= 0:
        raise ValueError("Positive smooth interval and mesh required")
    solver = FiniteDynamics(model, n, cap, cutoff, scheme)
    tick = perf_counter()
    state = solver.vacuum()
    saved = [(0.0, state, 0, 0.0, 0.0)]
    state = solver.opening(opening)
    saved.append((opening, state, 0, 0.0, 0.0))
    time = opening
    steps = 0
    reason = None
    for endpoint in sorted({tmax, *[t for t in GRID if opening < t <= tmax]}):
        loss = discard = 0.0
        while time < endpoint:
            if perf_counter() - tick > budget:
                reason = "wall budget"
                break
            # Early geometric grid limits relative displacement until the square-root
            # singularity relaxes. The late physical step has a size-independent cap.
            h = min(mesh * time, mesh, endpoint - time)
            candidate, diagnostic = solver.step(state, time, h)
            if not np.all(np.isfinite(candidate.cores[len(candidate.cores) // 2])):
                reason = "nonfinite retraction"
                break
            state = candidate
            time += h
            steps += 1
            loss = max(loss, diagnostic["projected_out_max"])
            discard = max(discard, diagnostic["tt_loss"])
        if time > saved[-1][0]:
            saved.append((time, state, steps, loss, discard))
        if reason:
            break
    elapsed = perf_counter() - tick
    records = []
    for t, chart, steps_at, loss, discard in saved:
        a = chart.matrix()
        diagnostic = score(model, t, chart.mpo(), basis=solver.basis, dense_limit=10)
        w = np.linalg.eigvalsh(a)
        records.append(
            dict(
                t=t,
                steps=steps_at,
                signed=diagnostic["signed_actual"],
                negative=float(np.linalg.norm(np.minimum(w, 0))),
                norm=float(np.linalg.norm(a)),
                bond=chart.mpo().bond_dimension(),
                projected_out=loss,
                discard=discard,
            )
        )
    entry = dict(
        projector_revision=2,
        model=model,
        n=n,
        cap=cap,
        mesh=mesh,
        opening=opening,
        cutoff=cutoff,
        scheme=scheme,
        requested=tmax,
        reached=time,
        status=reason or "complete",
        steps=steps,
        evolution_seconds=elapsed,
        scoring_seconds=perf_counter() - tick - elapsed,
        records=records,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    prefix = "" if scheme == "midpoint" else scheme + "_"
    name = (
        f"{prefix}{model}_n{n}_c{cap}_m{mesh:g}_o{opening:g}_f{cutoff:g}_t{tmax:g}.json"
    )
    (OUT / name).write_text(json.dumps(entry, indent=2, allow_nan=False) + "\n")
    print(
        name,
        entry["status"],
        steps,
        round(elapsed, 2),
        [(v["t"], round(v["signed"], 7)) for v in records if v["t"] >= 0.1],
        flush=True,
    )
    return entry


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=("s120", "pump"))
    ap.add_argument("n", type=int)
    ap.add_argument("cap", type=int)
    ap.add_argument("tmax", type=float)
    ap.add_argument("--mesh", type=float, default=0.1)
    ap.add_argument("--opening", type=float, default=1 / 1024)
    ap.add_argument("--cutoff", type=float, default=1e-8)
    ap.add_argument("--budget", type=float, default=110)
    ap.add_argument(
        "--scheme",
        choices=("rk4", "midpoint", "guarded", "symmetric"),
        default="midpoint",
    )
    run(**vars(ap.parse_args()))
