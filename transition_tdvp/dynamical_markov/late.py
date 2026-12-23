"""Prepare independent numerical halves for the late spin-only bridge."""

import numpy as np
from .study import save, DATA
from .evolution import POLICY, mainpath
from dataclasses import replace
from .lift_run import trial
from .reference import rho, root

if __name__ == "__main__":
    rows = []
    store = DATA / "late"
    store.mkdir(exist_ok=True, parents=True)
    for n in (5, 7):
        for V in (0.0, 0.5):
            states, w = mainpath(n, V, replace(POLICY, curvature=0.0015, motion=0.18), end=8.0)
            for t, y, elapsed, calls, retries in states:
                rows.append(
                    dict(
                        n=n,
                        V=V,
                        w=0,
                        t=t,
                        standalone_s=w["opening"] + w["setup"] + elapsed,
                        error=np.linalg.norm(y - root(rho(n, V, t))),
                    )
                )
                if t in (4.0, 8.0):
                    np.save(store / f"{n}_{V:.1f}_A_{t:.9f}_0.npy", y)
            for width in [4, n]:
                ends, _ = trial(
                    n,
                    V,
                    width,
                    min(n, width + 2),
                    4 ** (n // 2) if width == n else 16,
                    0.05,
                    late=True,
                    repeat=True,
                    cache=store,
                )
                for r in ends:
                    if r["phase"] == "A":
                        rows.append(
                            {k: r[k] for k in ["n", "V", "w", "t", "standalone_s", "error"]}
                        )
            save("late_prepare", rows)
