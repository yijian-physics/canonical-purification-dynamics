"""Compare intrinsic rank after matching an exact local activity in each model."""

from math import exp
import numpy as np
from scipy.optimize import brentq
from ..coherent_long_time.pump import rates
from . import spatial_rank
from .reference_study import save


def pump_time(n, t, gamma):
    lam = rates(n)
    holes = exp(-gamma * t) * np.mean(np.exp(-lam * t))
    if holes <= 1 / n:
        return None

    def eq(s):
        return np.exp(-lam * s).mean() - holes

    upper = max(1.0, t)
    while eq(upper) > 0:
        upper *= 2
    return brentq(eq, 0.0, upper, xtol=1e-13)


def rows():
    for model, sizes in (("pump", (8, 32, 64, 128)), ("spin", (6, 8, 10))):
        for n in sizes:
            for t in (0.01, 0.125, 0.5, 1.0, 2.0, 8.0):
                t0 = pump_time(n, t, 1.0) if model == "pump" else 1.5 * t
                on = spatial_rank.rank_profile(model, n, t, 1.0)
                off = (
                    spatial_rank.rank_profile(model, n, t0, 0.0)
                    if t0 is not None
                    else {}
                )
                yield dict(
                    model=model,
                    n=n,
                    t_on=t,
                    t_original=t0,
                    matched=t0 is not None,
                    statistic="mean physical filling"
                    if model == "pump"
                    else "one-site Z magnetization",
                    detuned_necessary=on["necessary_permil"],
                    detuned_sufficient=on["sufficient_permil"],
                    original_necessary=off.get("necessary_permil"),
                    original_sufficient=off.get("sufficient_permil"),
                )


if __name__ == "__main__":
    print(save("activity_matched_ranks.csv", rows()), "same-activity rank comparisons")
