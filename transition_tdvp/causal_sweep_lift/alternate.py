"""Experimental lagged-correction control on published spin trajectories."""

from .pilot import *
from ..predictor_drift_lift.solver import insertion
from . import pilot


class Composed:
    def __init__(self, h, g, i, d, w):
        self.h = h
        self.g = g
        self.i = i
        self.d = d
        self.w = w
        self.rotation = h.rotation
        self.basis = h.basis
        self.residual = h.residual

    def act(self, x):
        t = self.h.act(x)
        return self.g.act(t.reshape(len(x) * 4**self.i, 4**self.d, -1)).reshape(t.shape)


class Relay(Pilot):
    depth = 8
    apply_coherent = True
    iterations = 8
    fast = 0
    threshold = 0.0000001

    def prior(self, l, w, x):
        out = np.zeros_like(x)
        if self.mem:
            a, b, store, step, age, *_ = self.mem[-1]
            if store and age < self.depth and step == len(self.history):
                cut, F = store
                if l <= cut <= l + w and self.y.tensors[cut].shape[0] == len(F):
                    out = insertion(self.y, l, w, cut, F)
        return out

    def remember(self, l, w, t):
        age = 0
        if self.mem and self.mem[-1][3] + 1 == len(self.history) and self.mem[-1][4] < self.depth:
            age = self.mem[-1][4] + 1
        self.mem = [(l, w, None, len(self.history), age, l, l + w)]
        self._residue = t * 0
        self.history[-1].setdefault("feedback", {})
        self.retain(self.history[-1], l, w, t)

    def _advance(self, j, d, K, start, trials):
        w = min(self.n - 1, 6)
        l = old.start(self.n, j, d, w)
        y = self.y
        x = old.block(y, l, w)
        f = y.tensors[0].reshape(4, -1).T if l else y.tensors[-1].reshape(-1, 4)
        G = moment(f)
        op = [base.embed(k, j - l, w) for k in K]
        prior = self.prior(l, w, x)
        dest = x + prior
        t, info = estimate(dest, w, op, 1, 1)
        err = 0.0
        if self.iterations:
            t, err = refine(dest, w, op, t, G, self.iterations, self.rate, self.ridge, self.accel)
        g = base.compact(rows(x, 0, w), rows(t, 0, w))
        z = g.act(x)
        self._map = lambda a, k: sum(h @ a @ adj(h) for h in op)
        meta = dict(
            kind="mix",
            j=j,
            d=d,
            gate_rank=len(g.rotation),
            off=l,
            r=w,
            chosen_r=w,
            defect=old.defect(g),
            check=err,
            queries=[],
            wide=w > 4,
            trials=[dict(selected=True, residual=g.residual)],
        )
        self.clock["fit_s"] += now() - start
        result = super()._apply(l, w, g, meta, x, z)
        self.remember(l, w, t)
        del self._residue, self._map
        return result

    def correct(self, l, w, g, x, z, meta, target, log):
        return g, z, target

    def _apply(self, j, d, g, meta, x=None, z=None):
        if not self.apply_coherent or meta["kind"] == "mix" or not self.mem or not self.mem[-1][2]:
            return super()._apply(j, d, g, meta, x, z)
        w = min(self.n - 1, 6)
        l = old.start(self.n, j, d, w)
        cut = self.mem[-1][2][0]
        l = (
            max(min(cut - 1, j, self.n - w), max(0, j + d - w))
            if cut == 1
            else min(max(cut + 1 - w, 0, j + d - w), min(j, self.n - w))
        )
        if not l < cut < l + w:
            return super()._apply(j, d, g, meta, x, z)
        self.y.move_center(max(1, l))
        x = old.block(self.y, l, w)
        p = self.prior(l, w, x)
        if norm(p) < self.threshold:
            return super()._apply(j, d, g, meta)
        h = base.compact(rows(x, 0, w), rows(x + p, 0, w))
        eff = Composed(h, g, j - l, d, w)
        t = g.act((x + p).reshape(len(x) * 4 ** (j - l), 4**d, -1)).reshape(x.shape)
        out = super()._apply(l, w, eff, meta)
        self.remember(l, w, t)
        return out


if __name__ == "__main__":
    import sys, threading, json
    from ..predictor_drift_lift.mesh import m

    threading.Thread(target=m.watchdog, daemon=True).start()
    pilot.Pilot = Relay
    for q in sys.argv[1:]:
        run(*json.loads(q))
