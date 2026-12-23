"""Fixed-cap, fresh spin-only controls. Save states for independent regrading."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
from ..compact_siip import scaling
from ..adaptive_spatial_siip.crossing import save, anchors, terms, generator, rss
from ..adaptive_spatial_siip.crossing_pair import digest
from ..scaling_adaptive_siip import prefix as ref


def run(out, cap):
    # Follow the original checkpoint sequence, including the .01 to .2 step selector.
    def accept(r, t, y):
        scaling.Runner.accept(r, t, y)
        if t >= (0.15 if cap == 8 else 0.10):
            raise ArithmeticError("calibration horizon")

    class Limit(scaling.Runner):
        pass

    Limit.accept = accept
    start = perf_counter()
    h, l = terms(17, 0.5)
    r = Limit(scaling.Policy(cap=cap), 180)
    g = list(generator(17, h, l))
    times = anchors(17, 1.2)
    try:
        r.init(times, (h, l), g)
        r.coupled(times, g)
    except ArithmeticError as e:
        r.info["status"] = str(e)
    except TimeoutError:
        r.info["status"] = "budget"
    states, s = r.finish()
    cost = perf_counter() - start
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (t, y) in enumerate(states):
        tick = perf_counter()
        raw = ref.chain_distance(y, ref.reference(17, t))
        rho = ref.radius(17, t)
        obs = perf_counter() - tick
        np.savez(out / f"y{i}.npz", t=t, *y)
        step = {} if not i else s["steps_log"][i - 1]
        rows.append(
            dict(
                i=i,
                cap=cap,
                t=t,
                raw=raw,
                old_radius=rho,
                old_upper=raw + rho + ref.GUARD,
                rank=max(a.shape[-1] for a in y),
                digest=digest([(t, y)]),
                observer=obs,
                **step,
            )
        )
    save(out / "steps.csv", rows)
    save(
        out / "info.csv",
        [dict(cap=cap, total_s=cost, rss=rss(), **{k: v for k, v in s.items() if np.isscalar(v)})],
    )
    print(cap, len(rows), t, cost, s["status"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("cap", type=int)
    a = p.parse_args()
    run(a.out / str(a.cap), a.cap)
