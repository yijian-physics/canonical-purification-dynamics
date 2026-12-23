"""Observer-only adapter for larger precomputed snapshots."""

import re
from .large import sample, target, record, model, probability
from ..dynamical_markov.spatial_reference import chain_distance


class Large:
    theta = 0.0
    d = 3

    def __init__(self, key):
        tag, n, v, k = re.fullmatch(r"big([sl])(\d+)v([0-9.]+)k(\d+)", key).groups()
        self.n = n = int(n)
        self.t = t = model.TIMES[int(k)]
        self.v = v = float(v)
        self.done = b = int(tag == "s")
        self.estimated = n > 15
        if self.estimated:
            from .large import guess as source
        else:
            from . import large as source
        self.source = source
        self.initial, self.rad = source.sample(n, v, t, b)
        job = source.record(n, v, t)
        self.p = p = probability(t)
        self.row = dict(
            n=n,
            t=t,
            v=v,
            kind="second" if b else "layer",
            j=2 * b,
            d=3,
            p=p,
            hash=job["states"][b]["hash"],
        )

    def measure(self, y, j, p):
        assert j == 2 * self.done
        if p == 0:
            return dict(raw=0.0, radius=self.rad or 0.0, estimated=self.estimated)
        a, e = self.source.target(self.n, self.v, self.t, self.done, p)
        return dict(raw=chain_distance(y, a), radius=e or 0.0, estimated=self.estimated)

    def advance(self, j, p):
        self.done += 1
