"""Finite-window unitary lift. No reference data and no model dispatch."""

from dataclasses import dataclass
from copy import deepcopy
from time import perf_counter as tick
import numpy as np
from factor_tdvp.tangent_solver import tn
from ..local_lift_comparison import core
from ..dynamical_markov.lift import DenseGate, doubled, flip


@dataclass(frozen=True)
class Policy:
    w: int = 4
    r: int = 6
    cap: int = 32
    fixed: bool = False
    cut: float = 2e-5
    budget: float = 0.002
    check: bool = True
    compare: bool = True
    conservative: bool = False


def block(y, j, w):
    if not j <= y.center < j + w:
        y.move_center(j)
    a = y.tensors[j]
    for b in y.tensors[j + 1 : j + w]:
        a = a.reshape(-1, b.shape[0]) @ b.reshape(b.shape[0], -1)
    return a.reshape(y.tensors[j].shape[0], 4**w, -1)


def physical(y, off, r):
    """Contract each half over physical reference and exterior before joining."""
    mid = r // 2
    if mid == 0 or y.tensors[off].shape[0] * y.tensors[off + r - 1].shape[-1] <= 24:
        return marginal(block(y, off, r), r)

    def half(cores, mirror):
        l = cores[0].shape[0]
        u = cores[0]
        for v in cores[1:]:
            u = u.reshape(-1, len(v)) @ v.reshape(len(v), -1)
        u = u.reshape(l, 4 ** len(cores), -1)
        if mirror:
            u = u.transpose(2, 1, 0)
        b = len(cores)
        t = u.reshape(len(u), *([2] * (2 * b)), u.shape[-1])
        t = np.moveaxis(t, tuple(range(1, 2 * b, 2)), tuple(range(b)))
        t = t.swapaxes(b, -1).reshape(2**b * u.shape[-1], -1)
        g = t @ t.conj().T
        return (
            g.reshape(2**b, u.shape[-1], 2**b, u.shape[-1]).transpose(0, 2, 1, 3).reshape(4**b, -1)
        )

    a, b = half(y.tensors[off : off + mid], False), half(y.tensors[off + mid : off + r], True)
    return (
        (a @ b.T)
        .reshape(2**mid, 2**mid, 2 ** (r - mid), -1)
        .transpose(0, 2, 1, 3)
        .reshape(2**r, -1)
    )


def marginal(x, w, anc=False):
    z = x.reshape(len(x), *([2] * (2 * w)), -1)
    idx = range(2 if anc else 1, 2 * w + 1, 2)
    t = np.moveaxis(z, tuple(idx), tuple(range(w))).reshape(2**w, -1)
    return t @ t.conj().T


def sub(a, n, j, w):
    z = a.reshape(2**j, 2**w, -1, 2**j, 2**w, 2 ** (n - j - w))
    return np.einsum("abcaec->be", z)


def dist(a, b):
    return np.linalg.norm(a - b)


def lift_basis(u, d):
    perm = [a for side in (0, 2 * d) for j in range(d) for a in (side + j, side + d + j)]
    return np.kron(u, u.conj()).reshape((2,) * (4 * d)).transpose(perm).reshape(4**d, 4**d)


def split(y, start, w, x, p):
    loss = 0.0
    peak = 1
    l, _, r = x.shape
    for k in range(w - 1):
        m = x.reshape(4 * l, -1)
        peak = max(peak, min(m.shape))
        u, s, v = np.linalg.svd(m, full_matrices=False)
        tail = np.r_[np.cumsum(s[::-1] ** 2)[::-1], 0.0]
        rank = min(p.cap, max(1, int(np.searchsorted(-tail, -max(1e-26, p.cut**2 / (w - 1))))))
        loss += tail[rank]
        y.tensors[start + k] = u[:, :rank].reshape(l, 4, rank)
        x = s[:rank, None] * v[:rank]
        l = rank
    y.center = start + w - 1
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm < 1.0e-14:
        raise ArithmeticError("invalid norm")
    y.tensors[y.center] = x.reshape(l, 4, r) / norm
    return float(loss), peak, float(norm)


def fit(a, b, off, w):
    def unfold(r):
        e, q = np.linalg.eigh((r + r.conj().T) * 0.5)
        keep = e > 2.0e-15 * e[-1]
        v = q[:, keep]
        z = (v * np.sqrt(e[keep])) @ v.conj().T
        d = len(r).bit_length() - 1
        return (
            tn.to_interleaved(z, d).reshape(4**off, 4**w, -1).transpose(1, 0, 2).reshape(4**w, -1)
        )

    start = tick()
    x, z = unfold(a), unfold(b)
    t = tick()
    # The two-column case is frequent on an isolated support.
    gate = core.fit_unfolded(x, z)
    return gate, t - start, tick() - t


def defect(g):
    v = g.rotation
    e = dist(v.conj().T @ v, np.eye(len(v)))
    if hasattr(g, "basis"):
        q = g.basis
        e += dist(q.conj().T @ q, np.eye(q.shape[1]))
    if not e < 1.0e-8:
        raise ArithmeticError("non-unitary gate")
    return float(e)


def start(n, j, d, w, left=False):
    return min(max(0, j - (w - d + int(left)) // 2), n - w)


class Adaptive:
    def __init__(self, n, policy=Policy(), y=None):
        self.n = n
        self.p = p = policy
        if not (n > 1 and 0 < p.w <= p.r and p.cap >= 1 and p.cut >= 0 and p.budget > 0):
            raise ValueError("invalid policy")
        self.y = tn.vacuum(n)
        self.y.max_bond = p.cap
        if y is not None:
            cores = y.tensors if hasattr(y, "tensors") else y
            if len(cores) != n:
                raise ValueError("size")
            self.y.tensors = [a.copy() for a in cores]
            self.y.center = n - 1
            self.y.move_center(0)
        self.height = np.zeros(n, int)
        self.history = []
        self.clock = dict(
            max_width=0,
            max_fit=0,
            work_bond=1,
            max_bond=self.y.bond_dimension(),
            fit_s=0.0,
            action_s=0.0,
            compress_s=0.0,
            discard=0.0,
            max_unitary_defect=0.0,
            fits=0,
            gates=0,
            block_elements=1,
            root_s=0.0,
            polar_s=0.0,
            marginal_s=0.0,
            check_s=0.0,
            max_rank=0,
        )

    def duplicate(self):
        x = object.__new__(type(self))
        x.n, x.p, x.y = self.n, self.p, deepcopy(self.y)
        x.clock = self.clock.copy()
        x.history = self.history.copy()
        x.height = self.height.copy()
        return x

    def bill(self):
        return dict(self.clock, depth=int(self.height.max()))

    def _apply(self, j, d, g, meta, x=None, z=None):
        c = self.clock
        t = tick()
        if x is None:
            meta["defect"] = defect(g)
            x = block(self.y, j, d)
            z = g.act(x)
        a = tick()
        loss, work, norm = split(self.y, j, d, z, self.p)
        t2 = tick()
        meta.update(
            left=j,
            width=d,
            cut=loss,
            drift=abs(norm**2 + loss - 1),
            displacement=np.sqrt(loss + (1 - norm) ** 2),
            rank=self.y.bond_dimension(),
        )
        c["action_s"] += a - t
        c["compress_s"] += t2 - a
        c["gates"] += 1
        c["discard"] += loss
        for key, v in [
            ("max_width", d),
            ("work_bond", work),
            ("max_bond", meta["rank"]),
            ("block_elements", x.size),
            ("max_unitary_defect", meta["defect"]),
        ]:
            c[key] = max(c[key], v)
        self.height[j : j + d] = 1 + max(self.height[j : j + d])
        self.history.append(meta)
        return j, d, g, loss

    def coherent(self, j, d, U):
        if U.shape != (2**d, 2**d) or not 0 <= j <= self.n - d:
            raise ValueError("bad physical gate")
        return self._apply(j, d, DenseGate(lift_basis(U, d)), dict(kind="unitary"))

    def step(self, op):
        if op.kind == "mix":
            return self.update(
                op.j, op.width, lambda a, k: (1 - op.arg) * a + op.arg * flip(a, op.j - k, op.width)
            )
        return self._apply(op.j, op.width, DenseGate(doubled(op)), dict(kind=op.kind))

    def update(self, j, d, channel):
        p, y, n, c = self.p, self.y, self.n, self.clock
        W, R = min(p.w, n - 1), min(p.r, n - 1)
        if not (1 <= d <= W and 0 <= j <= n - d):
            raise ValueError("channel exceeds proper support")
        t0 = tick()
        # The entire call including rejected proposals is confined to this interval.
        anchor = start(n, j, d, R)
        stop = anchor + R
        limit = p.budget / (max(1, c["fits"] + 1) if p.conservative else 1)
        query = []
        y.move_center(j)  # All proposals use the same orthonormal exterior gauges.
        cache = {}
        a_block = {}

        def attempt(w, r, reason, prior=None):
            left = start(n, j, d, w)
            off = min(max(anchor, start(n, j, d, r)), stop - r)
            off = max(left + w - r, min(off, left))
            assert anchor <= off <= left <= j and j + d <= left + w <= off + r <= stop
            t = tick()
            if (off, r) not in cache:
                rho = physical(y, off, r)
                cache[off, r] = rho, channel(rho, off)
            rho, sigma = cache[off, r]
            c["marginal_s"] += tick() - t
            g, root, polar = fit(rho, sigma, left - off, w)
            c["root_s"] += root
            c["polar_s"] += polar
            a = tick()
            delta = defect(g)
            if w not in a_block:
                a_block[w] = block(y, left, w)
            x = a_block[w]
            z = g.act(x)
            c["action_s"] += tick() - a
            t = tick()
            gap = dist(z, prior) if prior is not None else 0.0
            target = sub(sigma, r, left - off, w)
            err = (
                max(dist(marginal(z, w), target), dist(marginal(z, w, True), target.conj()))
                if p.check
                else 0.0
            )
            trial = dict(
                w=w,
                r=r,
                left=left,
                off=off,
                reason=reason,
                motion=dist(x, z),
                rank=len(g.rotation),
                residual=g.residual,
                check=err,
                gap=gap,
                defect=delta,
            )
            query.append(trial)
            c["check_s"] += tick() - t
            c["max_rank"] = max(c["max_rank"], len(g.rotation))
            c["max_unitary_defect"] = max(c["max_unitary_defect"], delta)
            return left, w, g, x, z, target, trial

        isolated = y.tensors[j].shape[0] == y.tensors[j + d - 1].shape[-1] == 1
        if p.fixed:
            choice = attempt(W, R, "fixed")
        elif isolated:
            choice = attempt(d, d, "product cuts")
        else:
            w = d
            r = min(R, w + 2)
            choice = attempt(w, r, "first halo")
            z = choice[4]
            q = choice[-1]
            score = max(q["check"], q["residual"])
            if r < R and (score > limit * 0.25 or dist(choice[3], z) > 0.07):
                trial = attempt(w, min(R, w + 3), "halo check", z if p.compare else None)
                if (
                    trial[-1]["gap"] > limit * 0.05
                    or trial[-1]["check"] <= q["check"]
                    or not p.compare
                ):
                    choice = trial
                r = R
            q = choice[-1]
            if w < W and max(q["check"], q["residual"], q["gap"] * 0.25) > limit:
                trial = attempt(W, R, "active expansion")
                if max(trial[-1]["check"], trial[-1]["residual"]) < max(q["check"], q["residual"]):
                    choice = trial
        left, w, g, x, z, target, q = choice
        lo = min(a["off"] for a in query)
        hi = max(a["off"] + a["r"] for a in query)
        c["fits"] += len(query)
        c["max_fit"] = max(c["max_fit"], hi - lo)
        c["fit_s"] += tick() - t0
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
            queries=query,
        )
        result = self._apply(left, w, g, meta, x, z)
        if p.check:
            t = tick()
            out = block(y, left, w)
            meta["post"] = max(
                dist(marginal(out, w), target), dist(marginal(out, w, True), target.conj())
            )
            c["check_s"] += tick() - t
        return result
