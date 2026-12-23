"""Hold each prepared spin input fixed and vary only the half-mix truncation."""

from time import perf_counter

from ..compact_siip.adaptive import evolve, expose
from ..dynamical_markov.model import TC, X, generator, terms
from ..dynamical_markov.spatial_reference import chain_distance
from .crossing import OUT, anchors, collect, save


def run():
    rows = []
    calls = []
    layers = []
    for n in (5, 7):
        for v in (0.0, 0.5):
            tick = perf_counter()
            H, L = terms(n, v)
            a, s = evolve(None, anchors(n, TC), generator(n, H, L), strings=(H, L), seconds=180.0)
            duration = perf_counter() - tick
            assert s["status"] == "complete"
            tag = dict(n=n, V=v)

            def add(states, log, runtime, k, limit):
                block = []
                logs = []
                collect(tag, log, states, runtime, TC, k, None, block, logs)
                rows.extend(dict(**tag, limit=limit, **r) for r in block)
                calls.extend(dict(**tag, limit=limit, **r) for r in logs)

            add(a, s, duration, -1, 0.0)
            prior = []
            for limit in (9.0, 11.0):
                y = [b.copy() for b in a[-1][1]]
                for k in range(n // 2):
                    tick = perf_counter()
                    b, info = expose(y, {2 * k: X, 2 * k + 2: X}, limit, seconds=180.0)
                    cost = perf_counter() - tick
                    assert info["status"] == "complete"
                    add(b, info, cost, k, limit)
                    y = b[-1][1]
                    if limit == 9.0:
                        prior.append(y)
                    layers.append(
                        dict(
                            **tag,
                            k=k,
                            limit=limit,
                            elapsed_s=cost,
                            error=rows[-1]["error"],
                            delta=rows[-1]["delta"],
                            change=chain_distance(y, prior[k]),
                        )
                    )
    save(OUT / "halfmix.csv", layers)
    save(OUT / "halfmix_steps.csv.gz", rows)
    save(OUT / "halfmix_calls.csv.gz", calls)
    print(
        "Max signed distance under exposure refinement",
        max(x["change"] for x in layers if x["limit"] == 11.0),
    )


if __name__ == "__main__":
    run()
