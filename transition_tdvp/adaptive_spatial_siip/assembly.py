"""Isolate cached generator data from state-dependent two-site work."""

from statistics import median
from time import perf_counter
from pathlib import Path
import numpy as np
from ..compact_siip.adaptive import evolve, tt
from ..compact_siip.tiles import Rails, Tiled
from ..pump_scaling.kernels import make_space
from ..dynamical_markov.model import generator, terms
from .crossing import save


def run():
    rows = []
    for n in [5, 7]:
        H, L = terms(n, 0.5)
        ws = list(generator(n, H, L))
        states, stats = evolve(None, [0.0, 0.001, 0.01, 0.2], ws, strings=(H, L))
        assert stats["status"] == "complete"
        previous = {}
        for trial in range(3):
            for reuse in [True, False] if trial % 2 == 0 else [False, True]:
                tick0 = perf_counter()
                cache = None
                count = 0
                assembly = source = basis = 0.0
                errors = []
                for j, (_, cores) in enumerate(states[1:]):
                    tick = perf_counter()
                    if not reuse or cache is None:
                        cache = Rails(ws)
                        count += 1
                    assembly += perf_counter() - tick
                    tick = perf_counter()
                    x = tt(cores)
                    obj = Tiled(make_space(x), x)
                    basis += perf_counter() - tick
                    tick = perf_counter()
                    b = obj.source(cache)
                    source += perf_counter() - tick
                    if j not in previous:
                        previous[j] = b.copy()
                    errors.append(np.linalg.norm(b - previous[j]))
                cost = perf_counter() - tick0
                assert max(errors) < 1.0e-12
                rows.append(
                    dict(
                        n=n,
                        trial=trial,
                        reuse=reuse,
                        elapsed=cost,
                        builds=count,
                        frames=len(errors),
                        assembly_s=assembly,
                        source_s=source,
                        basis_s=basis,
                        discrepancy=max(errors),
                    )
                )
        for reuse in [True, False]:
            group = [r for r in rows if r["reuse"] == reuse and r["n"] == n]
            print(
                n,
                reuse,
                [
                    (k, median(x[k] for x in group))
                    for k in ("frames", "assembly_s", "basis_s", "elapsed")
                ],
            )
    save(Path(__file__).with_name("accuracy_data") / "assembly.csv", rows)


if __name__ == "__main__":
    run()
