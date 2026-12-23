"""Reobserve late A clocks with a tighter Taylor error ledger, without feeding it back."""

import threading
from time import perf_counter as tick
import numpy as np
from .local import Adaptive
from .connected import old, watchdog, load, DATA, rss
from .large import reference, sr
from ..rank_controlled_siip.reference import sharper, basis
from ..dynamical_markov.lift_run import save


def main():
    threading.Thread(target=watchdog, daemon=True).start()
    d = load(DATA / "final/17_0.5_new.json.gz")
    run = Adaptive(17)
    out = []
    clocks = [0.001, 0.01] + [i / 100 for i in range(9, 21)]
    for t, h, flag in old.grid(clocks, 0.05):
        for op in old.strang(17, 0.5, h):
            run.step(op)
        if t < 0.17:
            continue
        stamp = tick()
        z, info = sharper.refine(t)
        y = basis.embed(z)
        r = sr.chain_distance(run.y.tensors, y)
        target, delta = reference.target(17, t)
        original = sr.chain_distance(target, run.y.tensors)
        row = next(x for x in d["rows"] if x["t"] == t and x["phase"] == "A")
        assert abs(original - row["error"]) < 1.0e-10 and abs(delta - row["radius"]) < 1e-10
        x = dict(
            t=t,
            raw=r,
            previous=original,
            first=original + delta + 2e-6,
            upper=r + info["radius"] + 2.0e-6,
            **info,
            observer=tick() - stamp,
            rss=rss(),
        )
        out.append(x)
        print(x, flush=True)
        save(DATA / "refinement.csv", out)


if __name__ == "__main__":
    main()
