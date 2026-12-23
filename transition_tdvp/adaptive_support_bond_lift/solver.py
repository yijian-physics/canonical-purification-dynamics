"""Adaptive support and spectral caps for the revised incoming-state lift.

No observer, model or reference imports. Only the provisional winner is corrected.
"""

from dataclasses import replace
from time import perf_counter as now
from copy import deepcopy
import numpy as np
from scipy.linalg import svd as scipy_svd
from ..context_corrected_lift import solver as base
from ..context_corrected_lift.feedback import Revised
from ..context_corrected_lift.predict import adj, rows, transport

old = base.old
norm = np.linalg.norm
TIERS = (32, 48, 64, 80, 128)
FIXED = {"44": (4, 4), "46": (4, 6), "66": (6, 6), "68": (6, 8), "rank": (4, 6), "wide": (6, 8)}
WORKSPACE = 1024 * 1024**2


def workspace(y, l, w, u, r):
    """Conservative scratch screen in bytes, including worst active polar and QR."""

    def block(i, k):
        return 4**k * y.tensors[i].shape[0] * y.tensors[i + k - 1].shape[-1]

    peak = max(
        block(i, k)
        for k in range(w, r + 1)
        for i in range(max(u, l + w - k), min(l, u + r - k) + 1)
    )
    b = block(l, w)
    p = min(4**w, 2 * (b // 4**w))
    estimate = 16 * (14 * peak + 16 * b + 12 * p * p + 18 * 4**r)
    return int(estimate), int(peak)


def propose(y, j, d, K, l, w, off, r):
    """Original predictor, retaining the projected target for fair paired comparison."""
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
        z = transport(a, k, [base.embed(g, j - u, k) for g in K])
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
                reason="paired transport",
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


def stable_fit(X, T):
    def svd(a):
        return scipy_svd(a, full_matrices=False, lapack_driver="gesvd")

    x, t = X, T
    if X.shape[1] > 48:
        u, s, v = svd(X)
        keep = s > 1.0e-11
        x, t = u[:, keep] * s[keep], T @ adj(v[keep])
    q, s, _ = svd(np.column_stack([x, t]))
    q = q[:, s > s[0] * 1.0e-13]
    u, _, v = svd((adj(q) @ t) @ adj(adj(q) @ x) + 1.0e-12 * np.eye(q.shape[1]))
    g = base.CompactGate(q, u @ v, 0.0)
    g.residual = float(norm(g.act(X[None])[0] - T))
    return g


def split(z, w, cap, cut, allowance):
    """Each SVD is valid only at the active prefix. No stale downstream factors."""
    l, _, right = z.shape
    cores = []
    cuts = []
    for i in range(w - 1):
        a = z.reshape(4 * l, -1)
        retry = False
        try:
            u, s, v = np.linalg.svd(a, full_matrices=False)
        except np.linalg.LinAlgError:
            retry = True
            u, s, v = scipy_svd(a, full_matrices=False, lapack_driver="gesvd")
        tail = np.r_[np.cumsum(s[::-1] ** 2)[::-1], 0.0]
        natural = max(1, int(np.searchsorted(-tail, -max(1.0e-26, cut**2 / (w - 1)))))
        # Spend only the unused part of the local compression allowance.
        room = max(0.0, allowance**2 - sum(c["discard"] ** 2 for c in cuts)) / (w - 1 - i)
        tiers = [k for k in TIERS if k <= cap] if allowance else [cap]
        bound = next((k for k in tiers if tail[min(k, len(s))] <= room), cap)
        rank = min(natural, bound)
        cuts.append(
            dict(
                rank=rank,
                full=len(s),
                natural=natural,
                cap=bound,
                discard=float(np.sqrt(tail[rank])),
                tails=[float(np.sqrt(tail[min(k, len(s))])) for k in TIERS],
                allowance=np.sqrt(room),
                retry=retry,
            )
        )
        cores.append(u[:, :rank].reshape(l, 4, rank))
        z = s[:rank, None] * v[:rank]
        l = rank
    size = norm(z)
    if not np.isfinite(size) or size < 1.0e-14:
        raise ArithmeticError("invalid local norm")
    cores.append(z.reshape(l, 4, right) / size)
    return cores, cuts, size


class Adaptive(Revised):
    def __init__(self, n, arm="joint", y=None, workspace_bytes=WORKSPACE):
        if arm not in (*FIXED, "joint", "width", "trigger"):
            raise ValueError(arm)
        cap = 128 if arm in ("rank", "joint", "wide") else 32
        super().__init__(n, y=y, policy=replace(base.local.Policy(), w=6, r=8, cap=cap))
        self.arm = arm
        self.workspace_bytes = workspace_bytes
        self.clock.update(estimated_peak=0, refused=0, proposals=0, rejected_s=0.0, rank_raises=0)
        self.failed = []

    def duplicate(self):
        c = super().duplicate()
        c.arm, c.workspace_bytes, c.failed = self.arm, self.workspace_bytes, self.failed.copy()
        return c

    def first(self, j, d):
        if self.arm in FIXED:
            return FIXED[self.arm]
        if self.arm == "trigger":
            return (4, 6)
        # With large outer bonds the small-window polar can cost more than a
        # tall six-site fit with few occupied columns. Use dimensions only.
        if self.n > 6:

            def cols(w):
                l = old.start(self.n, j, d, w)
                return self.y.tensors[l].shape[0] * self.y.tensors[l + w - 1].shape[-1]

            if cols(4) > 32 and cols(6) <= min(64, cols(4)):
                return (6, 6)
        return (4, 4)

    def more(self, q):
        w, r = q["w"], q["r"]
        if self.arm in FIXED:
            return None
        if self.arm == "trigger":
            return (6, 8) if w == 4 and q["residual"] >= 0.01 else None
        if w == 4 and r == 4:
            if max(q["residual"], 8 * q["check"], 50 * q["deficit"]) > 0.0015:
                return (4, 6)
        elif w == 4:
            if max(q["residual"], 5 * q["check"], q["leak"], 0.25 * q["gap"]) > 0.008:
                return (6, 8)
        elif r == 6 and max(q["residual"], 8 * q["check"], 15 * q["deficit"]) > 0.005:
            return (6, 8)
        return None

    def channel(self, j, d, K):
        n = self.n
        if not (0 <= j <= n - d and 0 < d <= min(n - 1, 4)):
            raise ValueError("invalid support")
        if norm(sum(adj(k) @ k for k in K) - np.eye(2**d)) > 1e-9:
            raise ValueError("incomplete map")
        start = now()
        backup = deepcopy(self.y)
        prior = self.clock.copy(), self.height.copy(), self.mem, len(self.history)
        trials = []
        try:
            self.y.move_center(j)
            return self._advance(j, d, K, start, trials)
        except Exception as ex:
            self.y = backup
            self.clock, self.height, self.mem, idx = prior
            del self.history[idx:]
            self.failed.append(dict(trials=trials, reason=type(ex).__name__, seconds=now() - start))
            raise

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
            x, g, T, parts = propose(self.y, j, d, K, l, w, off, r)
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

    def _apply(self, l, w, g, meta, x=None, z=None):
        if meta["kind"] == "mix":
            return self._commit(l, w, g, meta, x, z)
        start = now()
        checkpoint = deepcopy(self.y), self.clock.copy(), self.height.copy(), len(self.history)
        try:
            return self._commit(l, w, g, meta, x, z)
        except Exception as exc:
            self.y, self.clock, self.height, idx = checkpoint
            del self.history[idx:]
            self.failed.append(dict(trials=[], reason=type(exc).__name__, seconds=now() - start))
            raise

    def _commit(self, l, w, g, meta, x=None, z=None):
        c = self.clock
        mix = meta["kind"] == "mix"
        t = now()
        if not mix:
            mem, peak = workspace(self.y, l, w, l, w)
            if mem > self.workspace_bytes:
                raise MemoryError("coherent gate workspace")
            c["estimated_peak"] = max(c["estimated_peak"], mem)
            c["block_elements"] = max(c["block_elements"], peak)
            meta["defect"] = old.defect(g)
            x = old.block(self.y, l, w)
            z = g.act(x)
        c["action_s"] += now() - t
        if mix:
            t = now()
            target = self._map(old.marginal(x, w), l)
            feedback = meta["feedback"] = dict(
                accepted=False,
                reason="cold",
                age=0,
                lo=meta["off"],
                hi=meta["off"] + meta["r"],
                step=len(self.history),
            )
            if self.mem:
                g, z, target = self.correct(l, w, g, x, z, meta, target, feedback)
            feedback_s = now() - t
        stamp = now()
        # The same absolute TT-SVD cutoff applies at all ceilings. Bounded
        # soft tiers can stop below the numerical rank if the discarded norm fits.
        allowance = 0.0
        if self.arm in ("rank", "joint"):
            risk = next(q["residual"] for q in meta["trials"] if q["selected"]) if mix else 0.0
            allowance = min(0.0005, max(self.p.cut, 0.10 * (0.01 - risk))) / np.sqrt(
                1 + min(3, len(self.history))
            )
        cores, cuts, size = split(z, w, self.p.cap, self.p.cut, allowance)
        loss = sum(r["discard"] ** 2 for r in cuts)
        self.y.tensors[l : l + w] = cores
        self.y.center = l + w - 1
        meta.update(
            left=l,
            width=w,
            cut=loss,
            cuts=cuts,
            norm=size,
            allowance=allowance,
            drift=abs(size**2 + loss - 1),
            displacement=np.sqrt(loss + (1 - size) ** 2),
            rank=self.y.bond_dimension(),
        )
        c["rank_raises"] += sum(r["cap"] > 32 for r in cuts if allowance)
        c["compress_s"] += now() - stamp
        c["gates"] += 1
        c["discard"] += loss
        for k, val in [
            ("max_width", w),
            ("work_bond", max([1] + [r["full"] for r in cuts])),
            ("max_bond", meta["rank"]),
            ("max_unitary_defect", meta["defect"]),
        ]:
            c[k] = max(c[k], val)
        self.height[l : l + w] = 1 + max(self.height[l : l + w])
        self.history.append(meta)
        if mix:
            t = now()
            gap = target - old.marginal(old.block(self.y, l, w), w)
            feedback.update(bytes=gap.nbytes, gap=norm(gap))
            self.mem = [
                (l, w, gap, len(self.history), feedback["age"], feedback["lo"], feedback["hi"])
            ]
            feedback["seconds"] = feedback_s + now() - t
            c["feedback_s"] += feedback["seconds"]
        return l, w, g, loss
