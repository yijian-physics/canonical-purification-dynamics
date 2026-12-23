"""A bounded local unitary from overlapping response targets. Physical residual memory only."""

from copy import copy
from types import SimpleNamespace
import numpy as np
from ..interacting_scaling.policy import (
    Local,
    old,
    chart,
    compress,
    rows,
    polar,
    estimate,
    embed,
    split,
    norm,
    Paired,
)
from ..interacting_scaling.regression.lift import convert
from ..predictor_drift_lift.response import tangent, metric


def make(y, M, balanced=True, grow=True, feedback=False):
    a = convert(y, dict(small=4e-5, cut=3e-5, eps=3e-5, m=20))
    a.__class__ = Lift
    a.balanced, a.grow, a.feedback = balanced, grow, feedback
    a.messages = {}
    a.horizon = max(1, min(M, 2 * len(y)))
    a.limit = max(5.0e-6, min(4.0e-5, 0.0008 / M))
    return a


def apply(K, r):
    return sum(u @ r @ u.conj().T for u in K)


def restricted(K, j, d, l, w):
    # Require each Kraus to factor across the cut with a scaled isometry outside.
    # Return the TP map on the overlap, embedded in the saved interval.
    lo, hi = max(j, l), min(j + d, l + w)
    if lo >= hi:
        return []
    if j >= l and j + d <= l + w:
        return [embed(u, j - l, w) for u in K]
    order = [*range(lo - j, hi - j), *range(lo - j), *range(hi - j, d)]
    s = 2 ** (hi - lo)
    out = []
    for u in K:
        a = (
            u.reshape((2,) * (2 * d))
            .transpose(order + [k + d for k in order])
            .reshape(s, -1, s, 2**d // s)
            .transpose(0, 2, 1, 3)
            .reshape(s * s, -1)
        )
        f, z, g = np.linalg.svd(a, full_matrices=False)
        if z[0] < 1.0e-15:
            continue
        U = g[0].reshape(2**d // s, -1)
        if norm(z[1:]) > 1.0e-11 * z[0] or norm(U.conj().T @ U - np.eye(len(U)) / len(U)) > 1.0e-11:
            return None
        out.append(embed(f[:, 0].reshape(s, s) * z[0] / np.sqrt(len(U)), lo - l, w))
    return out


def transport(records, j, d, K, horizon):
    out = {}
    for key, (age, R) in records.items():
        if age >= horizon:
            continue
        ops = restricted(K, j, d, *key)
        if ops is None:
            continue
        out[key] = (age + 1, apply(ops, R) if ops else R)
    return out


def clone(a):
    b = copy(a)
    b.tensors = list(a.tensors)
    return b


def marginal(x, w, j, d):
    # Trace spectators and the entire retained or uncompressed exterior.
    t = x.reshape(len(x) * 4**j, 4**d, -1)
    return old.marginal(chart(t, d), d)


def predict(a, l, w, j, K):
    x = old.block(a, l, w)
    y = rows(x, 0, w)
    b, q, om = compress(y, 20, 3.0e-5)
    if q is None and y.shape[1] > 1:
        q = (y.T @ b) / np.maximum((b * b).sum(0), 1.0e-26)
    t, info = estimate(chart(b[None], w), w, [embed(k, j - l, w) for k in K], 1, 1)
    t = chart(t, w, True)[0]
    return SimpleNamespace(l=l, w=w, x=x, b=b, q=q, om=om, t=t, info=info)


def fold(a, j, K, base, L, R):
    # Fit only the gate interval. The additional isometry is contracted away.
    w, l = base.w, base.l
    p = predict(a, l - L, w + L + R, j, K)
    out = p.t - p.b
    if p.q is not None:
        out = out @ p.q.T
    out = out.reshape(4**p.w, len(p.x), -1).transpose(1, 0, 2)
    if L:
        c = a.tensors[l - 1]
        out = (c.reshape(-1, c.shape[-1]).T @ out.reshape(len(c) * 4, -1)).reshape(
            c.shape[-1], -1, out.shape[-1]
        )
    if R:
        c = a.tensors[l + w]
        out = (out.reshape(-1, 4 * c.shape[-1]) @ c.reshape(len(c), -1).T).reshape(
            len(out), -1, len(c)
        )
    out = rows(out, 0, w)
    return out @ base.q if base.q is not None else out


def cols(a, l, w):
    return len(a.tensors[l]) * a.tensors[l + w - 1].shape[-1]


def trial(a, p, t, j, d, want):
    l, w = p.l, p.w
    g = polar(p.b, t, 1.0e-8)
    y = g.act(p.b[None])[0]
    z = g.act(p.x)
    defect = old.defect(g)
    temp = clone(a.a)
    lost, work, length = split(temp, l, w, z, a.p)
    post = old.block(temp, l, w)
    discrepancy = want - marginal(post, w, j - l, d)
    log = dict(
        prediction=norm(t - p.b),
        pred_marginal=norm(want - marginal(t[None], w, j - l, d)),
        fit_defect=norm(t - y),
        fit_marginal=norm(want - marginal(z, w, j - l, d)),
        post_marginal=norm(discrepancy),
        defect=defect,
        discard=lost,
        work=work,
        displacement=float(np.hypot(np.sqrt(lost), 1 - length)),
        movement=norm(p.x - z),
        gate_rank=len(g.rotation),
    )
    return SimpleNamespace(g=g, state=temp, t=t, error=discrepancy, log=log)


def better(new, prior):
    return new.log["post_marginal"] <= prior.log["post_marginal"] and new.log[
        "displacement"
    ] <= max(4.0e-5, prior.log["displacement"] * 1.25)


def cosine(x, y):
    d = norm(x) * norm(y)
    return None if d < 1.0e-20 else float(np.vdot(x, y).real / d)


class Lift(Local):
    def coherent(self, j, d, U):
        result = super().coherent(j, d, U)
        self.messages.clear()
        return result

    def channel(self, j, d, K):
        # No live update until one gate and its SVD have passed all checks.
        original = self.a
        self.a = clone(original)
        try:
            return self._propose(j, d, K)
        except Exception:
            self.a = original
            raise

    def _propose(self, j, d, K):
        if not (0 <= j <= self.n - d and 1 <= d <= 3 and self.n > d):
            raise ValueError("support")
        H = sum(k.conj().T @ k for k in K)
        if norm(H - np.eye(2**d)) > 1e-10:
            raise ValueError("not TP")
        if all(np.array_equal(k, k[0, 0] * np.eye(len(k))) for k in K):
            # Exact identity, including q=0. No truncation of a stationary input.
            g = old.DenseGate(np.eye(4**d))
            self.history.append(
                dict(
                    left=j,
                    width=d,
                    rank=self.a.bond_dimension(),
                    discard=0.0,
                    defect=old.defect(g),
                    retained=0,
                    omitted=0.0,
                    prediction=0.0,
                    fit_defect=0.0,
                    post_marginal=0.0,
                    displacement=0.0,
                    feedback=dict(accepted=False, age=0, reason="identity"),
                    trials=[],
                )
            )
            return j, d, Paired(g, d), 0.0
        x = old.block(self.a, j, d)
        before = marginal(x, d, 0, d)
        want = apply(K, before)
        r = norm(want - before)
        w = min(self.width, max(d, 3 if r < 4.0e-6 else 4 if r < 4.0e-5 else 5))
        l = old.start(self.n, j, d, w)
        log = {}
        p = predict(self.a, l, w, j, K)
        g = polar(p.b, p.t, self.reg)
        signal = norm(g.act(p.b[None])[0] - p.t)
        log.update(trigger=signal, base_width=w)
        if self.grow and w == 5 and self.n > 6 and signal > self.limit:
            l2 = old.start(self.n, j, d, 6)
            if cols(self.a, l2, 6) <= 160:
                l, w = l2, 6
                p = predict(self.a, l, w, j, K)
        best = trial(self, p, p.t, j, d, want)
        trials = [dict(kind="direct", **best.log)]
        if (
            self.balanced
            and self.n > w + 1
            and w >= 5
            and r > 2.0e-5
            and (w < 6 or signal > 1.0e-4)
        ):
            vectors = []
            for L, R in [(1, 0), (0, 1)]:
                if l >= L and l + w + R <= self.n and cols(self.a, l - L, w + 1) <= 64:
                    vectors.append(fold(self.a, j, K, p, L, R))
            if vectors:
                t = p.b + sum(vectors) / len(vectors)
                alt = trial(self, p, t, j, d, want)
                ok = better(alt, best)
                trials.append(
                    dict(
                        kind="context",
                        count=len(vectors),
                        accepted=ok,
                        reason="accepted" if ok else "marginal or split",
                        **alt.log,
                    )
                )
                if ok:
                    best = alt
        records = transport(self.messages, j, d, K, self.horizon) if self.feedback else {}
        key = (j, d)
        feedback = dict(age=0, accepted=False, reason="empty" if self.feedback else "disabled")
        if key in records:
            age, R = records[key]
            factor = 0.7 * np.exp(-age / self.horizon)
            feedback.update(
                age=age,
                prior=norm(R),
                cosine=cosine(R, best.error),
                reason="disabled" if not self.feedback else "floor",
            )
            if (
                self.feedback
                and 1.0e-10 < norm(R) < 0.01
                and norm(best.error) > 1.0e-9
                and r > 1.0e-8
            ):
                B = chart(best.t[None], w)
                H = embed(metric(want, R, 1.0e-6), j - l, w)
                correction = chart(tangent(B, w, H), w, True)[0]
                gain = min(
                    factor,
                    0.0008 / (norm(correction) + 1e-20),
                    0.10 * best.log["prediction"] / (norm(correction) + 1e-20),
                )
                alt = trial(self, p, best.t + gain * correction, j, d, want)
                ok = better(alt, best)
                feedback.update(
                    accepted=ok,
                    reason="accepted" if ok else "no gain",
                    gain=gain,
                    shift=norm(correction) * gain,
                )
                trials.append(dict(kind="prior", accepted=ok, **alt.log))
                if ok:
                    best = alt
        if self.feedback:
            records[key] = (0, best.error)
        log.update(
            **best.log,
            feedback=feedback,
            trials=trials,
            left=l,
            width=w,
            cols=len(p.x) * p.x.shape[-1],
            retained=p.b.shape[1],
            omitted=p.om,
            rank=best.state.bond_dimension(),
            moment_bytes=sum(M.nbytes for _, M in records.values()),
            local_change=r,
        )
        self.a = best.state
        self.work = max(self.work, best.log["work"])
        self.height[l : l + w] = max(self.height[l : l + w]) + 1
        self.messages = records
        self.history.append(log)
        return l, w, Paired(best.g, w), best.log["discard"]
