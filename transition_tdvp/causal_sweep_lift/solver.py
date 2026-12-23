"""One paired gate per operation with a bounded handoff to the next window."""

from copy import deepcopy
from dataclasses import replace
from time import perf_counter as now
import numpy as np
from .cold import Context
from .moments import extend, combine, refine
from ..predictor_drift_lift.solver import (
    adj,
    base,
    old,
    norm,
    rows,
    workspace,
    estimate,
    insertion,
    stable_fit,
)


class Composed:
    """A compact steering unitary followed by an embedded physical conjugation."""

    def __init__(self, h, g, i, d, w):
        self.h = h
        self.g = g
        self.i = i
        self.d = d
        self.w = w
        self.rotation = h.rotation
        self.basis = h.basis
        self.residual = h.residual

    def physical(self, x):
        return self.g.act(x.reshape(len(x) * 4**self.i, 4**self.d, -1)).reshape(x.shape)

    def act(self, x):
        return self.physical(self.h.act(x))


def polar(x, t, w):
    X, T = rows(x, 0, w), rows(t, 0, w)
    try:
        return base.compact(X, T)
    except np.linalg.LinAlgError:
        return stable_fit(X, T)


class Lift(Context):
    horizon = 8
    life = 16
    iterations = 8
    threshold = 1.0e-7
    steer = True
    carry = True
    tight = True

    def __init__(self, n, y=None, **kwargs):
        super().__init__(n, y=y, **kwargs)
        self.edges = {}

    def duplicate(self):
        obj = super().duplicate()
        obj.edges = deepcopy(self.edges)
        for key in ("horizon", "life", "iterations", "threshold", "steer", "carry", "tight"):
            setattr(obj, key, getattr(self, key))
        return obj

    def regauge(self, cut, U):
        super().regauge(cut, U)
        # The basis changes on a left cut by U, on a right cut by its conjugate.
        for side, (pos, stamp, G) in self.edges.items():
            if pos == cut:
                V = U if side == 0 else U.conj()
                self.edges[side] = (cut, stamp, adj(V) @ G @ np.kron(V, V.conj()))

    def channel(self, j, d, K):
        # The inherited center shift precedes the fit. A crossing QR changes
        # the insertion chart, even if the bond dimension is unchanged.
        mem, edges = self.mem, self.edges
        try:
            if mem and mem[-1][2]:
                cut = mem[-1][2][0]
                if (self.y.center < cut) != (j < cut):
                    self.mem = []
            return super().channel(j, d, K)
        except Exception:
            self.mem, self.edges = mem, edges
            raise

    def _emit(self, l, w, meta):
        """Only inspect emitted cores in W. Never fetch an extra spectator."""
        a = self.y
        end = l + w
        count = len(self.history)
        cache = {}
        for side, (cut, stamp, G) in self.edges.items():
            outside = cut <= l if side == 0 else cut >= end
            if outside and count - stamp <= self.life:
                cache[side] = (cut, stamp, G)
        if w >= 2 and a.tensors[end - 1].shape[2] == 1:
            a.move_center(end - 2)
        emitted = []
        for side, start, stop in [(0, l, l + 1), (1, end, end - 1)]:
            idx = start if side == 0 else stop
            if not (idx < a.center if side == 0 else idx > a.center):
                continue
            core = a.tensors[idx]
            if side == 1:
                core = core.transpose(2, 1, 0)
            if max(core.shape) > 4:
                continue
            if start in (0, self.n):
                G = None
                stamp = count
            elif side in cache and cache[side][0] == start:
                _, stamp, G = cache[side]
            else:
                continue
            cache[side] = (stop, stamp, extend(G, core))
            emitted.append((side, stop))
        meta.update(moment_bytes=sum(x[2].nbytes for x in cache.values()), emitted=emitted)
        self.edges = cache

    def _moments(self, l, w, x):
        out = []
        ages = []
        for side, (cut, r) in enumerate([(l, x.shape[0]), (l + w, x.shape[2])]):
            if cut in (0, self.n):
                assert r == 1
                out.append(np.ones((1, 1)))
                continue
            item = self.edges.get(side)
            if item is None or item[0] != cut or len(item[2]) != r:
                return None, []
            age = len(self.history) + 1 - item[1]
            if age > self.life:
                return None, []
            ages.append([side, cut, age])
            out.append(item[2])
        return combine(*out), ages

    def _prior(self, l, w, x):
        k = len(self.history)
        rec = dict(accepted=False, reason="empty", age=0, step=k, lo=l, hi=l + w, prior=0.0)
        if not self.mem or not self.carry:
            return x, rec
        a, b, store, step, age, lo, hi = self.mem[-1]
        if step != k or age >= self.horizon or store is None or min(a + b, l + w) <= max(a, l):
            rec["reason"] = "reset"
            return x, rec
        cut, F = store
        if not l <= cut <= l + w or self.y.tensors[cut].shape[0] != len(F):
            rec["reason"] = "outside or rank"
            return x, rec
        p = insertion(self.y, l, w, cut, F)
        size = norm(p)
        if size > 0.00500001 or size < self.threshold:
            rec["reason"] = "scale"
            return x, rec
        rec.update(
            age=age + 1,
            lo=min(lo, l),
            hi=max(hi, l + w),
            accepted=True,
            prior=size,
            reason="insert",
            source_cut=cut,
            internal=l < cut < l + w,
        )
        return x + p, rec

    def _advance(self, j, d, K, start, trials):
        # No causal information on a fresh call. Use the separately frozen
        # context selector, also on windows beyond the small-column budget.
        if not self.history:
            return super()._advance(j, d, K, start, trials)
        w = min(self.n - 1, 6)
        l = old.start(self.n, j, d, w)
        y = self.y
        cols = y.tensors[l].shape[0] * y.tensors[l + w - 1].shape[-1]
        mem, peak = workspace(y, l, w, l, w)
        extra = 16 * 4**w * (10 * cols + 2 * cols**2 + 5)
        if cols > 4 or mem + extra > self.workspace_bytes or w < d:
            self.mem = []
            result = super()._advance(j, d, K, start, trials)
            self.edges = {}
            return result
        x = old.block(y, l, w)
        G, ages = self._moments(l, w, x)
        ops = [base.embed(k, j - l, w) for k in K]
        want, log = self._prior(l, w, x)
        t, info = estimate(want, w, ops, 1, 1)
        if self.iterations and G is not None and cols > 1:
            t, detail = refine(want, w, ops, t, G, self.iterations)
            info.update(detail)
        g = polar(x, t, w)
        z = g.act(x)
        self._map = lambda a, begin: sum(h @ a @ adj(h) for h in ops)
        target = self._map(old.marginal(x, w), l)
        defect = old.defect(g)
        check = max(
            norm(old.marginal(z, w) - target), norm(old.marginal(z, w, True) - target.conj())
        )
        trial = dict(
            left=l,
            w=w,
            off=l,
            r=w,
            residual=g.residual,
            defect=defect,
            check=check,
            rank=len(g.rotation),
            motion=norm(x - z),
            deficit=abs(1.0 - norm(t)),
            gap=0.0,
            leak=0.0,
            reason="occupied",
            estimated_bytes=mem + extra,
            selected=True,
            seconds=now() - start,
        )
        trials.append(trial)
        query = dict(trial, response=info, elements=x.size, mass=norm(t), weight=1.0)
        meta = dict(
            kind="mix",
            j=j,
            d=d,
            gate_rank=len(g.rotation),
            off=l,
            r=w,
            chosen_r=w,
            defect=defect,
            check=check,
            queries=[query],
            wide=w > 4,
            trials=trials,
            moments=ages,
        )
        self.clock["proposals"] += 1
        self.clock["fit_s"] += now() - start
        try:
            result = self._save(l, w, g, meta, x, z, t, log, mem + extra, peak)
            stamp = now()
            out = old.block(y, l, w)
            meta["post"] = max(
                norm(old.marginal(out, w) - target),
                norm(old.marginal(out, w, True) - target.conj()),
            )
            self.clock["check_s"] += now() - stamp
            return result
        finally:
            del self._map

    def _save(self, l, w, g, meta, x, z, t, log, mem, peak):
        c = self.clock
        self.mem = []
        c["fits"] += 1
        c["estimated_peak"] = max(c["estimated_peak"], mem)
        c["block_elements"] = max(c["block_elements"], peak)
        c["max_fit"] = max(c["max_fit"], w)
        c["max_rank"] = max(c["max_rank"], len(g.rotation))
        c["feedback_attempts"] += int(log["accepted"])
        c["feedback_accept"] += int(log["accepted"])
        meta.update(sweep=True, scratch=mem)
        result = self._split(l, w, g, meta, x, z)
        stamp = now()
        log["seconds"] = meta.get("feedback", {}).get("seconds", 0.0)
        meta["feedback"] = log
        self.mem = [(l, w, None, len(self.history), log["age"], log["lo"], log["hi"])]
        # The incoming insertion is already in t, including the current
        # operation. The only residual to be retained is t minus post-cut.
        self._residue = t - z
        try:
            self.retain(meta, l, w, z)
        finally:
            del self._residue
        self._emit(l, w, meta)
        fee = now() - stamp
        c["feedback_s"] += fee
        log["seconds"] += fee
        return result

    def _split(self, *args):
        prior = self.p, self.arm
        if self.tight:
            self.p = replace(self.p, cut=1.0e-9)
            self.arm = "width"
        try:
            return super()._commit(*args)
        finally:
            self.p, self.arm = prior

    def _commit(self, j, d, g, meta, x=None, z=None):
        if meta["kind"] == "mix":
            return super()._commit(j, d, g, meta, x, z)
        # A coherent factor can pay down an existing signed residual with
        # the same paired support bound, before its exact physical action.
        start = now()
        defect = old.defect(g)
        w = min(self.n - 1, 6)
        if self.steer and self.carry and self.mem and self.mem[-1][2] and d <= w:
            cut = self.mem[-1][2][0]
            left = max(j + d - w, cut + 1 - w, 0)
            right = min(j, cut - 1, self.n - w)
            if left <= right:
                l = max(left, min(right, old.start(self.n, j, d, w)))
                mem, peak = workspace(self.y, l, w, l, w)
                if peak <= 4 * 4**w and mem <= self.workspace_bytes:
                    meta.update(attempt=[l, w], scratch=mem)
                    self.clock["max_fit"] = max(w, self.clock["max_fit"])
                    self.clock["estimated_peak"] = max(mem, self.clock["estimated_peak"])
                    self.clock["block_elements"] = max(peak, self.clock["block_elements"])
                    # Keep the center on the old side of the virtual chart.
                    center = min(max(l, self.y.center), l + w - 1)
                    self.y.move_center(center)
                    a = old.block(self.y, l, w)
                    b, log = self._prior(l, w, a)
                    if log["accepted"]:
                        h = polar(a, b, w)
                        eff = Composed(h, g, j - l, d, w)
                        t = eff.physical(b)
                        out = eff.act(a)
                        e = norm(t - out)
                        before = norm(t - eff.physical(a))
                        err = old.defect(h)
                        if e <= before + 1.0e-10:
                            meta.update(
                                composed=True,
                                j=j,
                                d=d,
                                steering=err,
                                physical_defect=defect,
                                request=before,
                                remaining=e,
                            )
                            self.clock["fit_s"] += now() - start
                            result = self._save(l, w, eff, meta, a, out, t, log, mem, peak)
                            meta["defect"] = err + defect + err * defect
                            if not meta["defect"] < 1.0e-8:
                                raise ArithmeticError("nonunitary composite")
                            self.clock["max_unitary_defect"] = max(
                                self.clock["max_unitary_defect"], meta["defect"]
                            )
                            return result
                        meta["rejected_steering"] = e
                        self.clock["rejected_s"] += now() - start
        self.clock["fit_s"] += now() - start
        result = self._split(j, d, g, meta)
        self.mem = []
        self._emit(j, d, meta)
        return result

    def _apply(self, *args, **kwargs):
        mem, edges = self.mem, self.edges
        try:
            return super()._apply(*args, **kwargs)
        except Exception:
            self.mem, self.edges = mem, edges
            raise
