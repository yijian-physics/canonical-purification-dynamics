"""Isolated same-state contraction check, peak allocation and per-stage timers."""

from time import perf_counter as tick
import tracemalloc, threading
import numpy as np
from factor_tdvp.tangent_solver import tn
from .solver import physical, marginal, block, fit, defect
from .connected import DATA, old, rss, watchdog
from ..dynamical_markov.lift_run import save


def measure(fn):
    tracemalloc.start()
    start = tick()
    result = fn()
    t = tick() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, t, peak


def main():
    threading.Thread(target=watchdog, daemon=True).start()
    rng = np.random.default_rng(4172)
    y = tn.vacuum(14)
    ranks = [1, 4, 12] + [16] * 9 + [12, 4, 1]

    def make(d):
        return rng.normal(size=d) + 1j * rng.normal(size=d)

    y.tensors = [make((a, 4, b)) for a, b in zip(ranks, ranks[1:])]
    y.center = y.n - 1
    y.move_center(0)
    y.move_center(6)
    y.tensors[6] /= np.linalg.norm(y.tensors[6])
    records = []
    for w, r in ((2, 4), (3, 5), (4, 5), (4, 6), (5, 6), (5, 7), (6, 7)):
        j = 6 - (w - 2) // 2
        off = 6 - (r - 2) // 2
        a, t0, b0 = measure(lambda: marginal(block(y, off, r), r))
        f, t1, b1 = measure(lambda: physical(y, off, r))
        err = np.linalg.norm(a - f)
        assert err < 1.0e-11
        g, tf, bf = measure(lambda: fit(f, 0.9 * f + 0.1 * old.flip(f, 6 - off, 2), j - off, w))
        u, roots, polar = g
        defect_gate = defect(u)
        z, ta, ba = measure(lambda: u.act(block(y, j, w)))
        assert abs(np.linalg.norm(z) - 1) < 1e-10
        records.append(
            dict(
                w=w,
                r=r,
                full_s=t0,
                full_bytes=b0,
                halves_s=t1,
                halves_bytes=b1,
                err=err,
                roots=roots,
                polar=polar,
                fit_bytes=bf,
                fit_s=tf,
                rank=len(u.rotation),
                act_s=ta,
                act_bytes=ba,
                unitary=defect_gate,
                rss=rss(),
            )
        )
    save(DATA / "kernel.csv", records)


if __name__ == "__main__":
    main()
