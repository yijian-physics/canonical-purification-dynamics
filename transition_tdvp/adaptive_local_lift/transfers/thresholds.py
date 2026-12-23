"""Post-validation calibration on previously failed transfers. Unscored gate prefixes."""

from dataclasses import replace
from collections import Counter
from time import perf_counter
import argparse
import numpy as np
from ..solver import Adaptive, Policy
from . import channels, observer, historical, run
from ...offcritical_siip.spin_score import dense_blocks
from ...adaptive_spatial_siip.crossing import save


def pilot(name, budget):
    if name == "historical_00":
        case = historical.CASE
        y, times, g, _ = historical.supply(case)
    else:
        case = run.tr.grid()[int(name.split("_")[-1])]
        y, times, g, _ = run.tr.scale_input(case)
    z = run.transfer.mpo(y)
    z.move_center(0)
    alg = Adaptive(case.n, replace(Policy(), budget=budget), z)
    target = observer.Prefix(case)
    rows = []
    for u, t in zip(times, times[1:]):
        if t > 1.01 and name != "historical_00":
            break
        start = perf_counter()
        events = channels.sequence(case, t - u)
        for event in events:
            channels.dispatch(alg, event, alg.p.cap)
        elapsed = perf_counter() - start
        widths = Counter(x["width"] for x in alg.history[-len(events) :])
        if case.prep == "polarized":
            err = np.linalg.norm(
                run.transfer._contract(alg.y.tensors) - dense_blocks(case.n, t, case.gamma)
            )
        else:
            for event in events:
                target.advance(event)
            err = target.score(alg.y.tensors)[0]
        rows.append(
            dict(
                name=name,
                budget=budget,
                t=t,
                upper=err + run.tr.GUARD,
                seconds=elapsed,
                **{f"w{i}": widths[i] for i in range(1, 5)},
            )
        )
    print(name, budget, max(r["upper"] for r in rows), sum(r["seconds"] for r in rows), flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("budgets", nargs="+", type=float)
    p.add_argument("--out", required=True, type=run.Path)
    a = p.parse_args()
    save(a.out, [r for b in a.budgets for r in pilot(a.name, b)])
