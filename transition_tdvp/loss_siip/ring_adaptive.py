"""Shared midpoint controller on physical binary MPS at increasing ring size."""
import argparse
from pathlib import Path
from time import process_time

from ..swssb_unconditioned.study import write
from .integrate import evolve
from .ring import Adapter, generator
from .ring_study import OUT, QUARTERS, exact_errors, sample_states


def run(dest=OUT, extended=False):
    from .study import SHARED, EXTENDED
    cfg = EXTENDED if extended else SHARED
    prefix = "ring_extended" if extended else "ring_adaptive"
    costs, probes = [], []
    for prep in ("seeded", "pair"):
        for n in (16, 32, 64):
            model = Adapter(n, .8, prep)
            generator.cache_clear()
            tick = process_time()
            states, stats = evolve(model, [0., *QUARTERS], cfg)
            cpu = process_time() - tick
            times = [t for t, _ in states[1:]]
            rows = sample_states(model, states, probes=times, seed0=83000)
            check = {}
            if n == 16:
                check = dict(zip((t for t, _ in states), exact_errors(model, states)))
            for row in rows:
                row["exact_siip"] = check.get(row["t"], "")
            peak = max(r["siip_estimate"] for r in rows)
            final = rows[-1]["siip_estimate"]
            costs.append(dict(n=n, alpha=model.alpha, prep=prep, cap=cfg.cap,
                              iterations=cfg.iterations, rtol=cfg.rtol,
                              curvature=cfg.curvature, motion=cfg.motion, cpu_s=cpu, **stats,
                              sampled_peak=peak, sampled_final=final,
                              exact_peak=max(check.values(), default=""),
                              exact_final=check.get(1., "")))
            probes.extend(rows)
            print(n, prep, stats["steps"], stats["missed"], peak, final, cpu, flush=True)
            write(prefix, costs, dest)
            write(prefix+"_samples", probes, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    run(args.out, args.extended)
