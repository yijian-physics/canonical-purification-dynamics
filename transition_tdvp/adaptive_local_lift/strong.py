"""Extra observer ceiling for a borderline 17-spin A endpoint. Never used for gate design."""

import sys, threading
import numpy as np
from time import perf_counter as tick
from .ranked_runs import paired_weight as pw
from .late import DATA, watchdog, save, rss


def square(z):
    for core in z:
        a, _, b = core.shape
        t = core[:, :9, :].reshape(a, 3, 3, b)
        q = np.empty((a * a, 10, b * b), complex)
        for i in range(3):
            for j in range(3):
                q[:, 3 * i + j, :] = np.einsum(
                    "akp,bkq->abpq", t[:, i], t[:, j].conj(), optimize=True
                ).reshape(a * a, b * b)
        q[:, 9, :] = np.kron(core[:, 9, :], core[:, 9, :].conj())
        yield q


def run(ceiling):
    t = 0.2
    start = tick()
    a, info = pw.coupled.taylor(8, t, budget=1e-13, tol=1e-14)
    base = pw.trial(t, 2, 2, 1e-8)
    z = pw.trial(t, 2, 2, 1e-8, ceiling)
    w = pw.coupled.fit(8, t, 0.25, 1e-5, 1e-6)
    sign = pw.coupled.chain_distance(z, pw.coupled.square(w))
    gap = pw.coupled.chain_distance(z, base)
    err, cut = pw.coupled.truncate(pw.sharper.difference(a, list(square(z))), 1e-13, ceiling=96)
    weighted = pw.bound(err, 0.00003)
    r = np.sqrt(256 * (info["tail"] + info["rounding"] + cut) + weighted) + (1 + np.sqrt(2)) * sign
    return dict(
        t=t,
        ceiling=ceiling,
        ridge=0.00003,
        **info,
        sign=sign,
        gap=gap,
        weighted=weighted,
        cut=cut,
        delta=r,
        total=r + gap,
        rss_mib=rss(),
        cumulative_s=tick() - start,
    )


if __name__ == "__main__":
    threading.Thread(target=watchdog, daemon=True).start()
    if sys.argv[1] == "24":
        save(DATA / "weighted.csv", list(pw.run(0.2)))
    else:
        r = run(int(sys.argv[1]))
        print(r)
        save(DATA / ("weighted" + sys.argv[1] + ".csv"), [r])
