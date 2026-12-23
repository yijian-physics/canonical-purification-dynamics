"""Calibrate the sampled signed estimator against complete small-ring amplitudes."""

import json
import numpy as np
from .scaling_observer import MARKS, OUT
from .scaling_reference import advance_population, estimate
from .study import exact_populations
from .tensor import ConditionalRing


def run(n=12):
    rows = []
    times = [t for t in MARKS if t <= 8]
    for alpha in (0.05, 0.8):
        for prep in ("uniform", "pairs"):
            x = ConditionalRing(n, 12, prep, layout="moving")
            ref = ConditionalRing(n, 32, prep)
            last = 0.0
            for j, (t, p) in enumerate(
                zip(times, exact_populations(n, alpha, prep, times))
            ):
                for state, sub, linear in ((x, 0.25, False), (ref, 0.0625, True)):
                    now = last
                    while now < t:
                        h = min(sub, t - now)
                        if linear:
                            advance_population(state, alpha, h)
                        else:
                            state.step(alpha, h, 2)
                        now = t if h == t - now else now + h
                rho = ref.dense()
                rho /= rho.sum()
                rho = np.maximum(rho, 0)
                rho /= rho.sum()
                exact = np.sqrt(np.maximum(p, 0))
                score = estimate(
                    x.tensors,
                    ref.tensors,
                    8192,
                    order_x=np.array(x.order),
                    order_p=np.array(ref.order),
                )
                rows.append(
                    dict(
                        alpha=alpha,
                        prep=prep,
                        n=n,
                        t=t,
                        exact_signed=float(np.linalg.norm(x.dense() - exact)),
                        exact_physical_tt_signed=float(
                            np.linalg.norm(x.dense() - np.sqrt(rho))
                        ),
                        positive_part_reference_difference=float(
                            np.linalg.norm(exact - np.sqrt(rho))
                        ),
                        **score,
                    )
                )
                last = t
    path = OUT / f"scaling_validation_n{n}.json"
    path.write_text(
        json.dumps(
            dict(
                n=n,
                root_cap=12,
                root_dt=0.25,
                reference_cap=32,
                reference_dt=0.0625,
                rows=rows,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(path.name, len(rows), "observations", flush=True)


if __name__ == "__main__":
    run()
