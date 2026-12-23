"""Additional early physical prefixes. Run by path from the pinned checkout."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import threading
from time import perf_counter
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))

from transition_tdvp.adaptive_spatial_siip import crossing as protocol
from transition_tdvp.compact_siip import ranked
from transition_tdvp.rank_controlled_siip import reference
from transition_tdvp.rank_controlled_siip.bath import phase, layer
from transition_tdvp.rank_controlled_siip.reference import sharper, basis
from transition_tdvp.scaling_adaptive_siip import cross, prefix as ref

PIN = "207591a1bc8339f9ba1346a53b7e9dfcaa934968"
BUDGET = {11: 180.0, 13: 180.0, 17: 180.0, 25: 180.0, 33: 120.0}
LAYER_BUDGET = 60.0


def schedule(n):
    clocks = [0.001, 0.01]
    if n == 17:
        clocks.extend(j / 100 for j in range(9, 20))
    if n <= 17:
        clocks.append(0.2)
    return [0.0, *clocks], [0.001, 0.01] + ([0.2] if n <= 13 else [])


@lru_cache(maxsize=2)
def goal(n, t, k, p):
    if n <= 13:
        target, margin = reference.dense_target(n // 2, t, k, p)
        return target, margin, "dense Taylor"
    assert k == 0 and p == 0 or t <= 0.01
    target, margin = reference.target(n, t, k, p)
    kind = reference.kind(n, t)
    if kind in ("prefix", "trajectory"):
        margin = min(margin, phase.radius(n, t))
        kind = "bounded split"
    return target, margin, kind


def measure(y, t, k, u, final):
    n = len(y)
    start = perf_counter()
    p = 0.0 if final else float(-0.5 * np.expm1(-2 * u))
    target, d, kind = goal(n, t, max(0, k + int(final)), p)
    raw = ref.chain_distance(y, target)
    if n == 17 and k < 0 and 0.04 < t <= 0.2 and abs(raw - 0.01) <= d + ref.GUARD:
        refined, info = sharper.refine(t)
        if info["radius"] < d:
            raw = ref.chain_distance(y, basis.embed(refined))
            d = info["radius"]
            kind = "weighted Taylor"
    drift, skew = ref.metrics(y)
    return dict(
        phase="A" if k < 0 else "B",
        t=t,
        k=k,
        u=u,
        final=int(final),
        p=p,
        error=raw,
        delta=d + ref.GUARD,
        quality=kind,
        drift=drift,
        skew=skew,
        bond=max(z.shape[-1] for z in y),
        digest=ref.digest([(t, y)]),
        observer_s=perf_counter() - start,
    )


def run(n, path):
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == PIN
    assert not subprocess.check_output(["git", "status", "--porcelain"])
    layer.threads()
    threading.Thread(target=cross.watchdog, daemon=True).start()
    sys.addaudithook(cross.guard_archive)
    path.mkdir(parents=True, exist_ok=False)
    A, B = schedule(n)
    policy = ranked.Policy()
    rows = []
    calls = []
    layers = []
    tick = perf_counter()
    h, l = protocol.terms(n, 0.5)
    states, info = ranked.evolve(
        None, A, protocol.generator(n, h, l), policy=policy, strings=(h, l), seconds=BUDGET[n]
    )
    total = perf_counter() - tick
    extra = max(0.0, total - info["seconds"])
    calls.append(
        dict(
            phase_id="A",
            k_id=-1,
            time_id=A[-1],
            measured_s=total,
            accepted=len(states) - 1,
            **protocol.scalar(info),
        )
    )
    print(n, "A", info["status"], states[-1][0], total, flush=True)
    assert len(states) == len(info["steps_log"]) + 1
    inputs = {}
    for i, (t, y) in enumerate(states):
        obs = measure(y, t, -1, 0.0, False)
        dt = 0 if i == 0 else info["steps_log"][i - 1]["elapsed_s"] + extra
        rows.append(dict(idx=i, elapsed_s=dt, **obs))
        if t in B:
            inputs[t] = (dt, y)
    protocol.save(path / "steps.csv.gz", rows)
    for t, (spin_s, y) in inputs.items():
        tick = perf_counter()
        z = [a.copy() for a in y]
        stop, flip = protocol.exposure(t, 9.0)
        assert not flip
        elapsed = perf_counter() - tick
        done = 0
        for k in range(n // 2):
            if elapsed >= LAYER_BUDGET:
                break
            tick = perf_counter()
            seq, s = ranked.expose(
                z,
                {2 * k: protocol.X, 2 * k + 2: protocol.X},
                stop,
                seconds=LAYER_BUDGET - elapsed,
                policy=policy,
            )
            dt = perf_counter() - tick
            elapsed += dt
            calls.append(
                dict(
                    phase_id="B",
                    k_id=k,
                    time_id=t,
                    measured_s=dt,
                    accepted=len(seq) - 1,
                    **protocol.scalar(s),
                )
            )
            for j, (u, x) in enumerate(seq):
                final = j == len(seq) - 1 and s["status"] == "complete"
                rows.append(dict(idx=j, **measure(x, t, k, u, final)))
            if s["status"] != "complete":
                break
            z = seq[-1][1]
            done += 1
        layers.append(dict(t=t, spin_s=spin_s, layer_s=elapsed, done=done))
        print(n, "B", t, done, elapsed, flush=True)
    protocol.save(path / "calls.csv.gz", calls)
    protocol.save(path / "steps.csv.gz", rows)
    protocol.save(path / "layers.csv", layers)
    meta = dict(
        pin=PIN,
        files=cross.sources(),
        driver=cross.digest(Path(__file__)),
        solver=ranked.__name__,
        policy=vars(policy),
        A=A,
        B=B,
        seconds=BUDGET[n],
        layer_seconds=LAYER_BUDGET,
        high_water_mib=protocol.rss(),
    )
    (path / "run.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, choices=BUDGET)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.n, a.out / "new" / f"early_{a.n}")
