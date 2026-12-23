"""Higher root-trial bond and trace-duality metric controls for one observer."""

from pathlib import Path
import threading
from time import perf_counter
import numpy as np
from .refine import T, trial, coupled, sharper, layer, cross, protocol


def square(z):
    # Same local exchange blocks as coupled.square. Increase the reference ceiling
    # to 24 here, subject to the existing process-wide memory guard.
    for core in z:
        l, _, r = core.shape
        assert max(l, r) <= 24
        x = core[:, :9, :].reshape(l, 3, 3, r)
        a = np.empty((l * l, 10, r * r), complex)
        a[:, :9, :] = np.einsum("aijp,bkjq->abikpq", x, x.conj(), optimize=True).reshape(
            l * l, 9, r * r
        )
        a[:, 9, :] = np.kron(core[:, 9, :], core[:, 9, :].conj())
        yield a


def run(t):
    start = perf_counter()
    a, info = coupled.taylor(8, t, budget=1.0e-13, tol=1.0e-14)
    old = trial(t, 2, 2, 1.0e-8)
    w = coupled.fit(8, t, 0.25, 1.0e-5, 1.0e-6)
    for ceiling in (20, 24):
        z = trial(t, 2, 2, 1.0e-8, ceiling)
        sign = coupled.chain_distance(z, coupled.square(w))
        gap = coupled.chain_distance(z, old)
        err, cut = coupled.truncate(sharper.difference(a, list(square(z))), 1.0e-13, ceiling=96)
        for ridge in (0.03, 0.003, 0.0003):
            weighted = sharper.trace_upper(err, sweeps=3, ridge=ridge)
            d = (
                np.sqrt(256 * (info["tail"] + info["rounding"] + cut) + weighted)
                + (1 + np.sqrt(2)) * sign
            )
            yield dict(
                t=t,
                ceiling=ceiling,
                ridge=ridge,
                **info,
                sign=sign,
                gap=gap,
                weighted=weighted,
                cut=cut,
                delta=d,
                total=d + gap,
                rss_mib=protocol.rss(),
                cumulative_s=perf_counter() - start,
            )


if __name__ == "__main__":
    layer.threads()
    threading.Thread(target=cross.watchdog, daemon=True).start()
    rows = []
    for row in run(T):
        print(row, flush=True)
        rows.append(row)
        protocol.save(Path(__file__).with_name("higher.csv"), rows)
