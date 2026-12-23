"""Incoming weighted local gates. No observer routines."""

from copy import deepcopy
from time import perf_counter as now
import numpy as np
from ..adaptive_local_lift import local, solver as old
from ..dynamical_markov.lift import flip
from .predict import adj, matrices, paired, rows, transport
from ..local_lift_comparison.core import fit_unfolded, CompactGate

norm = np.linalg.norm


def embed(g, i, k):
    return np.kron(np.kron(np.eye(1 << i), g), np.eye((1 << (k - i)) // len(g)))


def kraus(channel, j, d):
    """Process matrix of a complex-linear local channel in its own frame."""
    n = 2**d
    E = np.eye(n * n).reshape(n * n, n, n)
    a = (
        np.stack([channel(e, j) for e in E])
        .reshape(n, n, n, n)
        .transpose(2, 0, 3, 1)
        .reshape(n * n, n * n)
    )
    s, u = np.linalg.eigh((a + adj(a)) * 0.5)
    if min(s) < -1.0e-10:
        raise ValueError("non-CP")
    return [np.sqrt(v) * x.reshape(n, n) for v, x in zip(s, u.T) if v > 1e-14]


def collapse(y, z, l, w, off, r):
    """Use exterior isometries to return predicted rows to the W frame."""
    for k in range(off, l):
        a = y.tensors[k]
        z = adj(a.reshape(-1, a.shape[-1])) @ z.reshape(a.shape[0] * 4, -1)
    for k in reversed(range(l + w, off + r)):
        a = y.tensors[k]
        z = z.reshape(-1, 4 * a.shape[-1]) @ adj(a.reshape(a.shape[0], -1))
    return z.reshape(y.tensors[l].shape[0], 4**w, y.tensors[l + w - 1].shape[-1])


def compact(X, T):
    # For wide matrices compress the common exterior, discarding a constant
    # orthogonal component in the least-squares objective.
    if X.shape[1] <= 48:
        return fit_unfolded(X, T)
    a, s, b = np.linalg.svd(X, full_matrices=False)
    keep = s > 1e-11
    g = fit_unfolded(a[:, keep] * s[keep], T @ adj(b[keep, :]))
    g.residual = float(norm(g.act(X[None])[0] - T))
    return g


def predict(y, j, d, K, l, w, R):
    x = old.block(y, l, w)
    off = old.start(y.n, j, d, R)
    choices = [(off, R)]
    if R > w:
        choices.extend((u, R - 1) for u in (off, off + 1) if u <= l and u + R - 1 >= l + w)
        if R > w + 1:
            choices.append((l, w))
    ts = []
    queries = []
    weights = []
    for u, r in choices:
        k = [embed(g, j - u, r) for g in K]
        b = old.block(y, u, r)
        t = transport(b, r, k)
        pred = collapse(y, t, l, w, u, r)
        gap = norm(pred - ts[0]) if ts else 0.0
        leak = np.sqrt(max(0.0, norm(t) ** 2 - norm(pred) ** 2))
        mass = norm(t)
        weight = 0.12 ** (R - r) / (1 + gap / 0.005)
        weights.append(weight)
        ts.append(pred)
        queries.append(
            dict(
                left=l,
                w=w,
                off=u,
                r=r,
                reason="paired transport",
                motion=norm(pred - x),
                leak=leak,
                mass=mass,
                weight=weight,
                gap=gap,
                elements=b.size,
            )
        )
    T = sum(z * a for z, a in zip(ts, weights)) / sum(weights)
    X = rows(x, 0, w)
    g = compact(X, rows(T, 0, w))
    return g, x, queries


class Context(local.Adaptive):
    def __init__(self, n, y=None, mode="combined", policy=local.Policy()):
        super().__init__(n, policy=policy, y=y)
        assert mode in ("single", "fit", "combined", "correction")
        self.mode = mode
        self.mem = []
        self.clock.update(feedback_s=0.0, feedback_attempts=0, feedback_accept=0)

    def duplicate(self):
        z = super().duplicate()
        z.mode = self.mode
        z.mem = deepcopy(self.mem)
        return z

    def step(self, op):
        if op.kind == "mix":
            if self.mode == "correction":
                # Use the identical permutation arithmetic and proposal rule.
                self._map = lambda a, u: (1 - op.arg) * a + op.arg * flip(a, op.j - u, op.width)
                try:
                    return super().update(op.j, op.width, self._map)
                finally:
                    del self._map
            d = op.width
            f = np.eye(1 << d)[np.arange(1 << d) ^ ((1 << (d - 1)) | 1)]
            return self.mix(op.j, d, op.arg, f)
        return super().step(op)

    def mix(self, j, d, q, F):
        return self.channel(j, d, [np.sqrt(1 - q) * np.eye(2**d), np.sqrt(q) * F])

    def update(self, j, d, channel):
        return self.channel(j, d, kraus(channel, j, d))

    def channel(self, j, d, K):
        if not (0 <= j <= self.n - d and 0 < d <= min(self.p.w, self.n - 1)):
            raise ValueError("support")
        if norm(sum(adj(k) @ k for k in K) - np.eye(2**d)) > 1.0e-9:
            raise ValueError("incomplete map")
        if self.mode == "correction":

            def apply(a, u):
                r = len(a).bit_length() - 1
                return sum(m @ a @ adj(m) for m in (embed(k, j - u, r) for k in K))

            self._map = apply
            try:
                return super().update(j, d, apply)
            finally:
                del self._map
        t0 = now()
        y = self.y
        w = min(self.n - 1, self.p.w)
        R = min(self.n - 1, self.p.r) if self.mode != "single" else w
        l = old.start(self.n, j, d, w)
        y.move_center(j)
        g, x, Q = predict(y, j, d, K, l, w, R)
        off = Q[0]["off"]
        c = self.clock
        c["max_fit"] = max(R, c["max_fit"])
        c["block_elements"] = max(c["block_elements"], max(q["elements"] for q in Q))
        c["max_rank"] = max(c["max_rank"], len(g.rotation))
        c["fits"] += len(Q)
        c["fit_s"] += now() - t0
        t = now()
        delta = old.defect(g)
        z = g.act(x)
        c["action_s"] += now() - t
        t = now()
        a = old.marginal(x, w)
        target = sum(m @ a @ adj(m) for m in (embed(k, j - l, w) for k in K))

        def check(b):
            return max(
                norm(old.marginal(b, w) - target), norm(old.marginal(b, w, True) - target.conj())
            )

        e = check(z)
        Q[0].update(rank=len(g.rotation), residual=g.residual, defect=delta, check=e)
        meta = dict(
            kind="mix",
            j=j,
            d=d,
            gate_rank=len(g.rotation),
            off=off,
            r=R,
            chosen_r=R,
            defect=delta,
            check=e,
            queries=Q,
            wide=True,
        )
        c["check_s"] += now() - t
        self._map = lambda a, u: sum(m @ a @ adj(m) for m in (embed(k, j - u, w) for k in K))
        try:
            result = self._apply(l, w, g, meta, x, z)
        finally:
            del self._map
        t = now()
        meta["post"] = check(old.block(y, l, w))
        c["check_s"] += now() - t
        return result

    def _apply(self, l, w, g, meta, x=None, z=None):
        if self.mode not in ("combined", "correction") or meta["kind"] != "mix":
            return super()._apply(l, w, g, meta, x, z)
        t = now()
        target = self._map(old.marginal(x, w), l)
        k = len(self.history)
        feedback = meta["feedback"] = dict(
            accepted=False, reason="cold", age=0, lo=meta["off"], hi=meta["off"] + meta["r"], step=k
        )
        if self.mem:
            g, z, target = self.correct(l, w, g, x, z, meta, target, feedback)
        elapsed = now() - t
        out = super()._apply(l, w, g, meta, x, z)
        t = now()
        gap = target - old.marginal(old.block(self.y, l, w), w)
        feedback.update(bytes=gap.nbytes, gap=norm(gap))
        self.mem = [(l, w, gap, k + 1, feedback["age"], feedback["lo"], feedback["hi"])]
        feedback["seconds"] = elapsed + now() - t
        self.clock["feedback_s"] += feedback["seconds"]
        return out

    depth = 3

    def correct(self, l, w, g, x, z, meta, target, log):
        """Carry a signed density innovation through the next overlapping map.

        The sole stored tensor is a small error matrix. At a moving boundary
        only its partial trace on the overlap survives. A crossing or a gap
        in the stream cannot silently be treated as the identity.
        """
        a, b, gap, step, age, lo, hi = self.mem[-1]
        i = max(l, a)
        h = min(a + b, l + w) - i
        if h < 1 or step != len(self.history) or age >= self.depth:
            log.update(
                reason="disjoint"
                if h < 1
                else ("intervening gate" if step != len(self.history) else "age")
            )
            return g, z, target
        self.clock["feedback_attempts"] += 1
        log.update(age=age + 1, overlap=h, lo=min(lo, log["lo"]), hi=max(hi, log["hi"]))
        delta = old.sub(gap, b, i - a, h)
        rho = old.marginal(x, w)

        def linear(H, r):
            s, u = np.linalg.eigh((r + adj(r)) * 0.5)
            return u @ ((adj(u) @ H @ u) / (np.maximum(s[:, None] + s[None, :], 0) + 1e-7)) @ adj(u)

        # Lift the overlapping physical discrepancy to W and evolve it by
        # the entire channel, even when it straddles the old boundary.
        H = embed(linear(delta, old.sub(rho, w, i - l, h)), i - l, w)
        innovation = self._map(H @ rho + rho @ H, l)
        b = old.marginal(z, w)
        H = linear(innovation, b)
        z0 = matrices(z, w)
        # A symmetric infinitesimal filter tangent at the *signed* amplitude.
        shift = paired(0.5 * (H @ z0 + z0 @ H), z, w)
        change = shift * min(1.0, 0.002 / (norm(shift) + 1e-20))
        log.update(raw=norm(shift), request=norm(change), innovation=norm(innovation))
        if norm(change) < 1e-9:
            log.update(reason="tiny")
            return g, z, target + innovation
        extra = compact(rows(z, 0, w), rows(z + change, 0, w))
        defect = old.defect(extra)
        zz = extra.act(z)
        log.update(
            change=norm(z - zz),
            residual=norm(zz - z - change),
            rank=len(extra.rotation),
            defect=defect,
        )
        self.clock["fits"] += 1
        self.clock["max_unitary_defect"] = max(self.clock["max_unitary_defect"], defect)
        if log["residual"] >= log["request"] or log["change"] > 0.00201:
            log.update(reason="rollback")
            return g, z, target + innovation
        # One effective unitary, one cut. No ungraded intermediate physical step.
        base = joint(g, extra)
        check = old.defect(base)
        assert norm(base.act(x) - zz) < 1e-9
        self.clock["feedback_accept"] += 1
        self.clock["max_rank"] = max(self.clock["max_rank"], len(base.rotation))
        meta.update(defect=max(meta["defect"], check), gate_rank=len(base.rotation))
        log.update(accepted=True, reason="accepted", effective_defect=check)
        return base, zz, target + innovation


def joint(g, h):
    q = np.linalg.qr(np.column_stack((g.basis, h.basis)), mode="reduced")[0]
    u = adj(q) @ h.act(g.act(q[None]))[0]
    return CompactGate(q, u, g.residual)
