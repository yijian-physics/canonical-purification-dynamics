"""Recheck successful settings in alternated order, no prefix observers."""

import numpy as np
from .study import save
from .evolution import mainpath, mixed
from .lift_run import trial, TIMES
from .reference import rho, root


def spins(n, V):
    states, w = mainpath(n, V)
    total = w["opening"] + w["setup"] + w["seconds"]
    available = {}
    for t, y, *_ in states:
        if t in TIMES:
            path, work = mixed(y, n, t)
            total += sum(a["setup"] + a["seconds"] + a["unitary"] for a in work)
            available[t] = path[-1][3]
    assert len(available) == len(TIMES) - 1
    errors = [np.linalg.norm(y - root(rho(n, V, t))) for t, y, *_ in states if t in TIMES]
    errors.extend(np.linalg.norm(z - root(rho(n, V, t, True))) for t, z in available.items())
    return total, w["opening"] + w["setup"] + w["seconds"], max(errors), w["bond"]


def polar(n, V):
    cap = 8 if n == 7 and V == 0.0 else 4 ** (n // 2)
    rows, _ = trial(n, V, n, n, cap, 0.1, repeat=True)
    return (
        rows[-1]["amortized_s"],
        rows[-2]["standalone_s"],
        max(a["error"] for a in rows if a["anchor"]),
        cap,
    )


if __name__ == "__main__":
    out = []
    for n in [5, 7]:
        for V in [0.0, 0.5]:
            for i in range(3):
                for f in [spins, polar] if i % 2 == 0 else [polar, spins]:
                    elapsed, spin, peak, cap = f(n, V)
                    assert peak + 2.0e-6 < 0.01
                    out.append(
                        dict(
                            method=f.__name__,
                            n=n,
                            V=V,
                            trial=i,
                            cap=cap,
                            total=elapsed,
                            continuous=spin,
                            common_peak=peak,
                        )
                    )
                    save("alternating", out)
