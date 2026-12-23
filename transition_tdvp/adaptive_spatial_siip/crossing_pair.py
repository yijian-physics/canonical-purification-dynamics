"""Replay two independent physical preparations and the joined candidate update."""

import hashlib
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import matrix_to_mpo

from ..compact_siip.adaptive import evolve, expose
from ..dynamical_markov.model import TC, X, generator, terms
from ..dynamical_markov.reference import rho, root
from ..dynamical_markov.spatial_reference import chain_distance
from .bridge import _target
from .crossing import OUT, anchors, collect, exposure, save
from .crossing_reference import GUARD, metrics


def digest(states):
    h = hashlib.sha256()
    for t, y in states:
        h.update(np.float64(t).tobytes())
        for a in y:
            h.update(np.array(a.shape, dtype="<i8").tobytes())
            h.update(a.tobytes())
    return h.hexdigest()


def prepare(n, V):
    tick = perf_counter()
    H, L = terms(n, V)
    clocks = anchors(n, TC)
    gen = generator(n, H, L)
    setup = perf_counter() - tick
    states, log = evolve(None, clocks, gen, strings=(H, L), seconds=180.0)
    dt = perf_counter() - tick
    assert log["status"] == "complete"
    tag = dict(n=n, V=V)
    rows = []
    calls = []
    collect(tag, log, states, dt, TC, -1, None, rows, calls)
    out = {}
    for t in (0.001, TC):
        i = next(i for i, r in enumerate(rows) if r["t"] == t)
        # The A solver is causal, so an accepted prefix through t is a replay
        # of exactly the same initial-value solve that stops at t.
        elapsed = setup + rows[i]["elapsed_s"]
        path = states[: i + 1]
        stage = list(rows[: i + 1])
        tick = perf_counter()
        z = [a.copy() for a in path[-1][1]]
        elapsed += perf_counter() - tick
        for k in range(n // 2):
            tick = perf_counter()
            u, det = exposure(t, 9.0)
            assert not det
            batch, s = expose(z, {2 * k: X, 2 * k + 2: X}, u, seconds=180.0)
            cost = perf_counter() - tick
            elapsed += cost
            assert s["status"] == "complete"
            z = batch[-1][1]
            collect(tag, s, batch, cost, t, k, None, stage, calls)
            path.extend(batch)
        out[t] = z, digest(path), elapsed, stage
    return out


def run():
    summary = []
    traces = []
    for n in (5, 7):
        for v in (0.0, 0.5):
            first = prepare(n, v)
            second = prepare(n, v)
            for t in (0.001, TC):
                z1, h1, s1, p1 = first[t]
                z2, h2, s2, p2 = second[t]
                assert h1 == h2 and len(p1) == len(p2)
                assert all(not np.shares_memory(a, b) for a, b in zip(z1, z2))
                start = perf_counter()
                joined, log = expose(z1 + z2, {n - 1: X, n: X}, 0.125, seconds=180.0)
                add = perf_counter() - start
                assert log["status"] == "complete"
                exact = matrix_to_mpo(root(rho(n, v, t, True)), n).tensors
                tag = dict(n=n, V=v, t=t)
                errors = []
                for i, (u, y) in enumerate(joined):
                    e = chain_distance(y, _target(exact, u))
                    d, sk = metrics(y)
                    errors.append(e)
                    traces.append(
                        dict(
                            **tag,
                            u=u,
                            idx=i,
                            error=e,
                            drift=d,
                            skew=sk,
                            bond=max(b.shape[-1] for b in y),
                        )
                    )
                before = max(r["pair_error"] for r in p1) + 2 * GUARD
                summary.append(
                    dict(
                        **tag,
                        left_hash=h1,
                        right_hash=h2,
                        left_s=s1,
                        right_s=s2,
                        add_s=add,
                        prep_rows=len(p1),
                        prep_upper=before,
                        peak=max(errors),
                        final=errors[-1],
                        passed=(max(errors) + 2 * GUARD < 0.01 and before < 0.01),
                        backend=log["backend"],
                        forces=log["forces"],
                    )
                )
                for side, records in [("left", p1), ("right", p2)]:
                    for r in records:
                        yield dict(**r, probe=t, n=n, V=v, side=side)
                save(OUT / "pair_check.csv", summary)
                save(OUT / "pair_check_steps.csv.gz", traces)
                print(n, v, t, before, max(errors), s1, s2, flush=True)


if __name__ == "__main__":
    save(OUT / "pair_preparations.csv.gz", list(run()))
