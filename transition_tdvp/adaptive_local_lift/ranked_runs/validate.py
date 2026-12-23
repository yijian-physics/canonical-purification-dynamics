"""Check the six-cell observer extension independently of the optimizer."""

import argparse
from pathlib import Path
import threading
from time import perf_counter
from unittest.mock import patch
import numpy as np

from . import dense13, early
from ...rank_controlled_siip.reference import basis, dense_density, dense_target
from ...adaptive_spatial_siip.crossing_reference import physical_prefix, matrix
from ...adaptive_spatial_siip.crossing_audit import read

HERE = Path(__file__).parent


def check(n, t):
    m = n // 2
    began = perf_counter()
    density, tail = dense_density(m, t)
    independent = basis.density(m, t)
    density_gap = np.linalg.norm(density - independent)
    p = -np.expm1(-t)
    for done, partial in [(0, 0.0), (1, 0.5 * p), (m, 0.0)]:
        tic = perf_counter()
        with patch.object(basis, "to_tt", dense13.bounded):
            tt, radius = dense_target(m, t, done, partial)
        if n == 9:
            u = -0.5 * np.log1p(-2 * partial)
            k = done if partial else done - 1
            err = np.linalg.norm(matrix(tt) - physical_prefix(n, 0.5, t, k, u, False, not partial))
        else:
            probs = np.zeros(m)
            probs[:done] = p
            if done < m:
                probs[done] = partial
            z = basis.principal(independent, probs)
            other = basis.embed(dense13.bounded(z, 1.0e-10))
            err = early.ref.chain_distance(tt, other)
        yield dict(
            n=n,
            t=t,
            done=done,
            p=partial,
            tail=tail,
            density_gap=density_gap,
            root_gap=err,
            radius=radius,
            rss_mib=early.protocol.rss(),
            query_s=perf_counter() - tic,
            cumulative_s=perf_counter() - began,
        )


def audit():
    data = read(HERE, "observer.csv")
    assert len(data) == 18
    assert {(int(r["n"]), r["t"], int(r["done"])) for r in data} == {
        (n, t, d) for n in [9, 13] for t in [0.001, 0.01, 0.2] for d in [0, 1, n // 2]
    }
    for r in data:
        assert r["tail"] <= 1.1e-15 and r["density_gap"] < 1.0e-12
        assert 0 <= r["root_gap"] < r["radius"] + early.ref.GUARD
        assert 0 <= r["radius"] < 1.0e-6 and 0 < r["rss_mib"] < 2048
        assert r["p"] == (-0.5 * np.expm1(-r["t"]) if r["done"] == 1 else 0.0)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if args.run:
        early.layer.threads()
        threading.Thread(target=early.cross.watchdog, daemon=True).start()
        data = []
        for n in [9, 13]:
            for t in [0.001, 0.01, 0.2]:
                data.extend(check(n, t))
                print(n, t, data[-1], flush=True)
        early.protocol.save(HERE / "observer.csv", data)
    print(len(audit()), "independent comparisons")
