"""Locally predicted paired gates, with an optional transported signed innovation."""

from time import perf_counter as now
from dataclasses import replace
import numpy as np
from ..adaptive_support_bond_lift.solver import (
    Adaptive,
    base,
    adj,
    old,
    rows,
    norm,
    workspace,
    stable_fit,
    WORKSPACE,
    transport,
)
from .response import estimate, metric, tangent


def propose(y, j, d, K, l, w, off, r, alpha=0.7, balance=1.0, active=True):
    """Use the same polar and overlapping-context rules as the baseline."""
    x = old.block(y, l, w)
    regions = [(off, r)]
    if r > w:
        regions.extend((i, r - 1) for i in (off, off + 1) if i <= l and i + r - 1 >= l + w)
        if r > w + 1:
            regions.append((l, w))
    means = []
    weights = []
    queries = []
    for u, k in regions:
        a = old.block(y, u, k)
        operators = [base.embed(g, j - u, k) for g in K]
        if active and k == r and w == r and a.size <= 262144:
            z, info = estimate(a, k, operators, alpha, balance)
        else:
            z = transport(a, k, operators)
            info = {}
        p = base.collapse(y, z, l, w, u, k)
        gap = norm(p - means[0]) if means else 0.0
        mass = norm(z)
        leak = np.sqrt(max(0.0, mass**2 - norm(p) ** 2))
        weight = 0.12 ** (r - k) / (1 + gap / 0.005)
        queries.append(
            dict(
                left=l,
                w=w,
                off=u,
                r=k,
                gap=gap,
                weight=weight,
                mass=mass,
                leak=leak,
                motion=norm(p - x),
                elements=a.size,
                reason="response" if info else "paired transport",
                response=info,
            )
        )
        means.append(p)
        weights.append(weight)
    target = sum(a * t for a, t in zip(means, weights)) / sum(weights)
    X, T = rows(x, 0, w), rows(target, 0, w)
    try:
        g = base.compact(X, T)
    except np.linalg.LinAlgError:
        # A finite LAPACK divide-and-conquer failure may be retried once by QR.
        g = stable_fit(X, T)
        queries[0]["svd_retry"] = True
    return x, g, target, queries


class Lift(Adaptive):
    alpha = 0.7
    balance = 1.0
    strength = 1.4
    carried = 1.0
    instant = 1.0

    def __init__(self, n, arm="joint", y=None, geometry=None, workspace_bytes=WORKSPACE):
        if arm not in ("baseline", "predict", "drift", "joint", "none", "instant"):
            raise ValueError(arm)
        super().__init__(n, arm="joint", y=y, workspace_bytes=workspace_bytes)
        self.variant = arm
        self.geometry = geometry

    def duplicate(self):
        c = super().duplicate()
        c.variant = self.variant
        c.geometry = self.geometry
        return c

    def first(self, j, d):
        if self.geometry:
            return tuple(map(int, self.geometry))
        return super().first(j, d)

    def more(self, q):
        if self.geometry:
            return None
        return super().more(q)

    def _advance(self, j, d, K, start, trials):
        c = self.clock
        n = self.n
        choice = self.first(j, d)
        queries = []
        best = None
        seen = set()
        while choice:
            w, r = [min(n - 1, k) for k in choice]
            if (w, r) in seen:
                break
            seen.add((w, r))
            assert len(seen) <= 4
            l = old.start(n, j, d, w)
            off = old.start(n, j, d, r)
            t = now()
            mem, peak = workspace(self.y, l, w, off, r)
            rec = dict(
                w=w,
                r=r,
                left=l,
                off=off,
                estimated_bytes=mem,
                selected=False,
                reason="initial" if not trials else ("halo" if trials[-1]["w"] == w else "support"),
            )
            trials.append(rec)
            c["proposals"] += 1
            if mem > self.workspace_bytes:
                rec.update(
                    seconds=now() - t,
                    reason="workspace",
                    residual=None,
                    check=None,
                    gap=None,
                    leak=None,
                )
                c["refused"] += 1
                if (
                    self.arm in ("width", "joint")
                    and r > w
                    and (w, w) not in seen
                    and len(seen) < 4
                ):
                    choice = (w, w)
                    continue
                if best is None:
                    raise MemoryError("local workspace screen")
                break
            c["estimated_peak"] = max(c["estimated_peak"], mem)
            c["block_elements"] = max(c["block_elements"], peak)
            x, g, T, parts = propose(
                self.y,
                j,
                d,
                K,
                l,
                w,
                off,
                r,
                self.alpha,
                self.balance,
                self.variant not in ("baseline", "drift"),
            )
            defect = old.defect(g)
            z = g.act(x)

            def channel(a, begin, w=w):
                return sum(m @ a @ adj(m) for m in (base.embed(k, j - begin, w) for k in K))

            rho = old.marginal(x, w)
            sigma = channel(rho, l)
            e = norm(old.marginal(z, w) - sigma)
            f = norm(old.marginal(z, w, True) - sigma.conj())
            check = max(e, f)
            rec.update(
                defect=defect,
                residual=g.residual,
                physical=e,
                reference=f,
                check=check,
                leak=parts[0]["leak"],
                gap=max(q["gap"] for q in parts),
                deficit=abs(1.0 - parts[0]["mass"]),
                motion=norm(z - x),
                rank=len(g.rotation),
                svd_retry=parts[0].get("svd_retry", False),
            )
            parts[0].update(residual=g.residual, rank=len(g.rotation), defect=defect, check=check)
            queries.extend(parts)
            c["fits"] += len(parts)
            c["max_rank"] = max(c["max_rank"], len(g.rotation))
            c["max_unitary_defect"] = max(c["max_unitary_defect"], defect)
            c["max_width"] = max(w, c["max_width"])
            accept = True
            if best is not None:
                last, h = best[:2]
                # Compare both unitaries in the new block on one predicted target.
                nested = x.reshape(len(x) * 4 ** (last["left"] - l), 4 ** last["w"], -1)
                old_z = h.act(nested).reshape(x.shape)
                common = norm(old_z - T)
                rec.update(
                    action_change=norm(z - old_z), prior_on_target=common, own_on_target=norm(z - T)
                )
                if self.arm != "trigger" and rec["own_on_target"] > common + 1e-7:
                    accept = False
            rec.update(seconds=now() - t)
            if accept:
                best = (rec, g, x, z, sigma, channel)
            choice = self.more(rec)
        if best is None:
            raise MemoryError("no proposal")
        q, g, x, z, sigma, mapping = best
        q["selected"] = True
        l, w = q["left"], q["w"]
        lo = min(a["off"] for a in queries)
        hi = max(a["off"] + a["r"] for a in queries)
        if hi - lo > min(8, n - 1):
            raise ValueError("query exceeds budget")
        c["max_fit"] = max(c["max_fit"], hi - lo)
        c["fit_s"] += now() - start
        c["rejected_s"] += sum(a["seconds"] for a in trials if not a["selected"])
        meta = dict(
            kind="mix",
            j=j,
            d=d,
            gate_rank=q["rank"],
            off=lo,
            r=hi - lo,
            chosen_r=q["r"],
            defect=q["defect"],
            check=q["check"],
            queries=queries,
            wide=w > 4,
            trials=trials,
        )
        self._map = mapping
        try:
            result = self._apply(l, w, g, meta, x, z)
        finally:
            del self._map
        t = now()
        b = old.block(self.y, l, w)
        meta["post"] = max(
            norm(old.marginal(b, w) - sigma), norm(old.marginal(b, w, True) - sigma.conj())
        )
        c["check_s"] += now() - t
        return result

    def correct(self, l, w, g, x, z, meta, target, log):
        if self.variant in ("baseline", "predict"):
            return super().correct(l, w, g, x, z, meta, target, log)
        if self.variant == "none":
            log.update(reason="disabled")
            return g, z, target
        a, b, gap, step, age, lo, hi = self.mem[-1]
        i = max(l, a)
        h = min(l + w, a + b) - i
        if h < 1 or step != len(self.history) or age >= self.depth:
            log.update(
                reason="disjoint"
                if h < 1
                else ("intervening gate" if step != len(self.history) else "age")
            )
            return g, z, target
        self.clock["feedback_attempts"] += 1
        log.update(age=age + 1, overlap=h, lo=min(lo, log["lo"]), hi=max(hi, log["hi"]))
        rho = old.marginal(x, w)
        delta = old.sub(gap, b, i - a, h)
        H = base.embed(metric(old.sub(rho, w, i - l, h), delta), i - l, w)
        B = old.marginal(z, w)
        if self.variant == "instant":
            H = np.zeros_like(H)
        innovation = self._map(H @ rho + rho @ H, l)
        prior = g.act(tangent(x, w, H))
        immediate = tangent(z, w, metric(B, target - B))
        shift = self.carried * prior + self.instant * immediate
        change = shift * min(self.strength, 0.002 / (norm(shift) + 1e-20))
        log.update(
            raw=norm(shift),
            prior=norm(prior),
            instant=norm(immediate),
            request=norm(change),
            innovation=norm(innovation),
        )
        if norm(change) < 1e-9:
            log.update(reason="tiny")
            return g, z, target + innovation
        extra = base.compact(rows(z, 0, w), rows(z + change, 0, w))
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
        eff = base.joint(g, extra)
        check = old.defect(eff)
        assert norm(eff.act(x) - zz) < 1e-9
        self.clock["feedback_accept"] += 1
        self.clock["max_rank"] = max(self.clock["max_rank"], len(eff.rotation))
        meta.update(defect=max(meta["defect"], check), gate_rank=len(eff.rotation))
        log.update(accepted=True, reason="accepted", effective_defect=check)
        return eff, zz, target + innovation
