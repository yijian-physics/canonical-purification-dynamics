"""Physical A checkpoints and independent B layers with all endpoint scores."""

import hashlib
from pathlib import Path
import os
from time import perf_counter

import numpy as np

from ...adaptive_spatial_siip import crossing as protocol
from ...scaling_adaptive_siip import prefix as ref

ROOT = Path(__file__).parent
DATA = ROOT / "data"
CLOCKS = (0.001, 0.01)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def threads():
    for key in (
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        assert os.environ.get(key) == "1"


def observe(states, t, k):
    rows = []
    for idx, (u, z) in enumerate(states):
        tick = perf_counter()
        n = len(z)
        time = u if k < 0 else t
        exposure = 0.0 if k < 0 else u
        p = -0.5 * np.expm1(-2 * exposure)
        upper = ref.radius(n, time)
        target = ref.reference(n, time, max(0, k), p)
        distance = ref.chain_distance(z, target)
        drift, skew = ref.metrics(z)
        rows.append(
            dict(
                n=n,
                t=time,
                k=k,
                u=exposure,
                idx=idx,
                p=p,
                error=distance,
                radius=upper,
                guard=ref.GUARD,
                upper=distance + upper + ref.GUARD,
                digest=ref.digest([(time, z)]),
                ranks=" ".join(str(a.shape[2]) for a in z[:-1]),
                drift=drift,
                skew=skew,
                observer_s=perf_counter() - tick,
            )
        )
    return rows


def run_b(path, y, t, budget, kernel, policy):
    tick = perf_counter()
    z = [a.copy() for a in y]
    end, flip = protocol.exposure(t, 9.0)
    assert not flip and t in CLOCKS
    charged = perf_counter() - tick
    rows, calls, forces = [], [], []
    n = len(z)
    for k in range(n // 2):
        if charged >= budget:
            break
        tick = perf_counter()
        states, s = kernel(
            z,
            {2 * k: protocol.X, 2 * k + 2: protocol.X},
            end,
            policy=policy,
            seconds=budget - charged,
        )
        dt = perf_counter() - tick
        charged += dt
        calls.append(
            dict(
                n=n,
                t=t,
                k=k,
                budget=budget,
                dt=dt,
                charged_s=charged,
                count=len(states),
                rss=protocol.rss(),
                **protocol.scalar(s),
            )
        )
        for j, r in enumerate(s.get("details", ())):
            forces.append({**r, "k": k, "idx": j, "ranks": " ".join(map(str, r["ranks"]))})
        rows.extend(observe(states, t, k))
        if s["status"] != "complete":
            break
        z = states[-1][1]
    protocol.save(path / "calls.csv", calls)
    protocol.save(path / "steps.csv.gz", rows)
    protocol.save(path / "forces.csv.gz", forces)
    print(
        path.name,
        n,
        t,
        budget,
        charged,
        sum(c["status"] == "complete" for c in calls),
        max(x["upper"] for x in rows),
        max(c["max_rank"] for c in calls),
        flush=True,
    )
