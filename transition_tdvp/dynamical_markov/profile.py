"""Isolate the storage change, the clock and the denominator treatment."""

import numpy as np
from time import perf_counter
from .model import terms, opening, spin, baseline, TIMES, generator
from .study import save
from .evolution import propagate, ProductSum, POLICY
from .reference import root, rho
from ..compact_siip.blocks import apply_mpo
from ..loss_siip.spin import supplied
from factor_tdvp.tangent_solver import matrix


def block(n, V, trial, variant):
    tick = perf_counter()
    H, L = terms(n, V)
    y = opening(n, H, L, 0.001)
    if variant == "same_cap8_start":
        y = matrix(supplied(y, n, 8))
        y = (y + y.conj().T) / 2
    source = ProductSum(sum(c * spin(n, o) for c, o in H), [np.sqrt(c) * spin(n, o) for c, o in L])
    if variant == "rails":
        cores = list(generator(n, H, L))
        source = lambda r: apply_mpo(cores, r)
    setup = perf_counter() - tick
    states, w = propagate(y, source, TIMES, POLICY, 1.0e-5 if variant != "undamped" else 0.0)
    return [(t, y) for t, y, *_ in states], setup + w["setup"] + w["seconds"], w


def profile():
    for n in (5, 7):
        for V in (0.0, 0.5):
            pairs = ["original", "active"]
            for i in range(3):
                for variant in pairs if i % 2 == 0 else pairs[::-1]:
                    if variant == "original":
                        path, w = baseline(n, V)
                        seconds = w["seconds"] + w["init"] + w["setup"] + w["opening"]
                    else:
                        path, seconds, w = block(n, V, i, variant)
                    yield n, V, variant, i, path, seconds, w
            for variant in ["undamped", "same_cap8_start", "rails"]:
                path, seconds, w = block(n, V, 0, variant)
                yield n, V, variant, 0, path, seconds, w


if __name__ == "__main__":
    rows = []
    endpoints = []
    for n, V, variant, i, path, seconds, w in profile():
        print(n, V, variant, i, round(seconds, 3), flush=True)
        key = dict(n=n, V=V, method=variant, trial=i)
        values = [dict(**key, t=t, error=np.linalg.norm(y - root(rho(n, V, t)))) for t, y in path]
        rows.append(
            dict(
                **key,
                elapsed=seconds,
                peak=max(r["error"] for r in values),
                final=values[-1]["error"],
                steps=w["steps"],
                forces=w["forces"],
                missed=w["missed"],
                residual=w["maxres"],
                actual_bond=w["bond"],
            )
        )
        endpoints.extend(values)
        save("profile", rows)
        save("profile_endpoints", endpoints)
