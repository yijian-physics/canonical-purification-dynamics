"""Development only. Test sensitivity to a once-emitted Schmidt product moment."""

from .cold import Context
from ..predictor_drift_lift.solver import base, old, adj, norm, rows, workspace
from ..predictor_drift_lift.response import matrices, paired, estimate
from dataclasses import replace
from time import perf_counter as now
import numpy as np


def moment(f):
    f = f.reshape(-1, 2, 2)
    return f.conj().reshape(len(f), 4) @ (f[:, None] @ adj(f)).reshape(-1, 4).T


def refine(x, w, K, t, G, m, rate, ridge, acc):
    b = matrices(x, w)
    y = matrices(t, w)
    r, d, _ = y.shape

    def density(B):
        return (G @ (B[:, None] @ adj(B)).reshape(r * r, d * d)).reshape(r, d, d)

    bb = density(b)
    c = sum(k @ bb @ adj(k) for k in K)
    M = (y @ adj(y)).sum(0)
    s, U = np.linalg.eigh(M)
    s = np.sqrt(np.maximum(s, 0.0))
    inv = rate / (s[:, None] + s + max(ridge * s[-1], 1e-13))
    prev = y
    best = None
    for j in range(m + 1):
        err = c - density(y)
        metric = norm(err)
        if best is None or metric < best[0]:
            best = metric, y
        if metric < 1e-12 or j == m or metric > 10 * best[0]:
            break
        shift = U @ ((adj(U) @ err @ U) * inv) @ adj(U)
        prev, y = y, y + shift + acc * (y - prev)
    return paired(best[1], x, w), best[0]


class Pilot(Context):
    iterations = 6
    rate = 0.85
    ridge = 0.002
    accel = 0.38
    cap = 0.005
    carry = 1.0

    def _advance(self, j, d, K, start, trials):
        w = min(self.n - 1, 6)
        l = old.start(self.n, j, d, w)
        y = self.y
        x = old.block(y, l, w)
        r = x.shape[0] * x.shape[2]
        if self.n != w + 1 or not self.history:
            return super()._advance(j, d, K, start, trials)
        # Diagnostic access to compute the moment directly, replaced by a
        # cached summary emitted during earlier local steps in production.
        f = y.tensors[0].reshape(4, -1).T if l else y.tensors[-1].reshape(-1, 4)
        G = moment(f)
        op = [base.embed(k, j - l, w) for k in K]
        t, info = estimate(x, w, op, 1, 1)
        err = 0.0
        if self.iterations:
            t, err = refine(x, w, op, t, G, self.iterations, self.rate, self.ridge, self.accel)
        g = base.compact(rows(x, 0, w), rows(t, 0, w))
        z = g.act(x)
        self._residue = t - z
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
        result = self._apply(l, w, g, meta, x, z)
        self.retain(meta, l, w, z)
        del self._residue, self._map
        return result

    def _apply(self, *a, **k):
        prev = self.p, self.arm
        self.arm = "width"
        self.p = replace(self.p, cut=1e-9)
        try:
            return super()._apply(*a, **k)
        finally:
            self.p, self.arm = prev


def run(n, v, t, h, settings):
    from ..predictor_drift_lift.mesh import m

    a = Pilot(n)
    for k, z in settings.items():
        setattr(a, k, z)
    ts = [0.001, 0.01, 0.2, 0.5, 1.0, 1.5, 2.0]
    ts = sorted(set([u for u in ts if u < t] + [t]))
    s = 0
    for time, dt, last in m.lift.grid(ts, h):
        start = now()
        for op in m.lift.strang(n, v, dt):
            a.step(op)
        s += now() - start
        if last:
            y = m.matrix(a.y.tensors)
            e = norm(y - m.ref.root(m.ref.rho(n, v, time)))
            print(
                settings,
                n,
                v,
                time,
                round(e, 7),
                round(norm(y - adj(y)), 7),
                round(s, 3),
                flush=True,
            )


if __name__ == "__main__":
    import sys, threading, json
    from ..predictor_drift_lift.mesh import m

    threading.Thread(target=m.watchdog, daemon=True).start()
    for q in sys.argv[1:]:
        n, v, t, h, args = json.loads(q)
        run(n, v, t, h, args)
