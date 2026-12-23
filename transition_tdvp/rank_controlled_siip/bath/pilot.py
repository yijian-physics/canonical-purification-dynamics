"""Repeat the first interacting bath from freshly generated identical A roots."""

import argparse
from dataclasses import asdict, replace
from functools import partial
import json
from time import perf_counter

from ...compact_siip import scaling, rank_retry, adaptive
from . import layer
from .layer import digest, protocol

MODES = ("default", "strict", "retry")


def run(mode, seconds, out):
    layer.threads()
    n, t = 65, 0.001
    root = out / f"pilot_{mode}_{seconds}"
    root.mkdir(parents=True, exist_ok=False)
    policy = scaling.Policy()
    tick = perf_counter()
    h, l = protocol.terms(n, 0.5)
    states, info = scaling.evolve(
        None, [0.0, t], protocol.generator(n, h, l), strings=(h, l), policy=policy, seconds=90.0
    )
    a_s = perf_counter() - tick
    assert info["status"] == "complete" and [u for u, _ in states] == [0.0, t]
    protocol.save(root / "a.csv", layer.observe(states, 0.0, -1))
    kernel = scaling.expose
    if mode == "retry":
        kernel = partial(rank_retry.expose_once, kernel)
    if mode == "strict":
        policy = replace(policy, inexact=0.0)
    layer.run_b(root, states[-1][1], t, seconds, kernel, policy)
    files = {
        mod.__name__: digest(mod.__file__)
        for mod in (layer, protocol, layer.ref, scaling, rank_retry, adaptive)
    }
    (root / "context.json").write_text(
        json.dumps(
            dict(
                driver=digest(__file__),
                files=files,
                a_s=a_s,
                mode=mode,
                policy=asdict(policy),
                budget=seconds,
                rss=protocol.rss(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=MODES)
    p.add_argument("--seconds", type=int, choices=(60, 120), default=60)
    p.add_argument("--out", type=layer.Path, default=layer.DATA)
    opts = p.parse_args()
    run(**vars(opts))
