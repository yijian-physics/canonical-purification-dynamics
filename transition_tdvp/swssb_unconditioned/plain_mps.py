"""Ordinary real binary MPS with a moving cut on a periodic lattice.

The virtual indices are plain SVD coordinates. Every local gate sees only
the incoming window marginal, with the leftmost site most significant.
"""

import numpy as np

from .reference import EDGE_SEED


def _join(cores):
    """Gather a contiguous storage interval into (left, states, right)."""
    a = cores[0]
    for b in cores[1:]:
        a = (a.reshape(-1, b.shape[0]) @ b.reshape(b.shape[0], -1)).reshape(
            a.shape[0], -1, b.shape[-1]
        )
    return a


def _split(a, cap):
    """Forward split of one site, returning the squared discarded norm."""
    d, _, r = a.shape
    block = a.reshape(2 * d, -1)
    try:
        u, s, vh = np.linalg.svd(block, full_matrices=False)
    except np.linalg.LinAlgError:
        from scipy.linalg import svd

        u, s, vh = svd(block, full_matrices=False, lapack_driver="gesvd")
    k = max(1, min(cap, np.count_nonzero(s > 1e-13 * s[0])))
    return (
        u[:, :k].reshape(d, 2, k),
        (s[:k, None] * vh[:k]).reshape(k, -1, r),
        float(s[k:] @ s[k:]),
    )


class MPS:
    """Plain binary tensor train with a product, pair or random edge preparation."""

    def __init__(self, n, density=0.5, cap=16):
        if not all(isinstance(x, (int, np.integer)) for x in (n, cap)) or n < 3 or cap < 1:
            raise ValueError("expected at least three sites and a positive integer bond cap")
        self.n, self.cap = int(n), int(cap)
        edge_input = density if density in EDGE_SEED else None
        if edge_input is not None:
            density = 0.0
        if density == "filled":
            density = 1.0
        if density == "dimer":
            if n % 2 or cap < 2:
                raise ValueError("the paired product requires even n and cap >= 2")
            first = np.eye(2).reshape(1, 2, 2) / np.sqrt(2)
            second = np.eye(2).reshape(2, 2, 1)
            self.tensors = [core.copy() for _ in range(n // 2) for core in (first, second)]
        else:
            if not 0 <= density <= 1:
                raise ValueError("density must be in [0, 1]")
            v = np.sqrt([1.0 - density, density]).reshape(1, 2, 1)
            self.tensors = [v.copy() for _ in range(n)]
        self.center = self.cut = self.gates = self.swaps = 0
        self.gate_cut = self.seam_cut = 0.0
        if edge_input is not None:
            self._edge_seed(edge_input, linear=False)

    def _edge_seed(self, prep, linear):
        """Random adjacent double flips applied to a one-site random seed.

        Along the open chain, adjoining a fresh zero bit gives two disjoint
        images for each word. Thus the linear average on square roots differs
        from the required root update only by a normalization factor. The last
        edge leaves the prepared vector invariant: its flip is the product of
        the preceding commuting flips. Include that edge as a direct check.
        """
        if self.cap < 2:
            raise ValueError("random edges require cap >= 2 while preparing the input")
        p = EDGE_SEED[prep]
        seed = np.array([1.0 - p, p])
        if not linear:
            seed = np.sqrt(seed)
        self.tensors[0] = seed.reshape(1, 2, 1)
        local = np.kron(0.5 * (np.eye(4) + np.fliplr(np.eye(4))), np.eye(2))
        for i in range(self.n):
            self.apply((i + 1) % self.n, 0, 0, lambda _: local)
        # Begin the timed physical evolution with the same cut as a product.
        for _ in range(min(self.cut, self.n - self.cut)):
            self._shift(self.cut > self.n // 2)
        self._move(0)
        self._normalize()
        self.gates = self.swaps = 0
        self.gate_cut = self.seam_cut = 0.0

    @property
    def order(self):
        return tuple((self.cut + i) % self.n for i in range(self.n))

    def bond_dimension(self):
        return max(c.shape[2] for c in self.tensors)

    def norm(self):
        return float(np.linalg.norm(self.tensors[self.center]))

    def _normalize(self):
        scale = self.norm()
        if not np.isfinite(scale) or scale == 0:
            raise ArithmeticError("cannot normalize the resulting MPS")
        self.tensors[self.center] /= scale

    def _move(self, target):
        t = self.tensors
        while self.center < target:
            i = self.center
            d, _, r = t[i].shape
            q, m = np.linalg.qr(t[i].reshape(2 * d, r))
            t[i] = q.reshape(d, 2, -1)
            t[i + 1] = (m @ t[i + 1].reshape(r, -1)).reshape(len(m), 2, -1)
            self.center += 1
        while self.center > target:
            i = self.center
            d, _, r = t[i].shape
            q, m = np.linalg.qr(t[i].reshape(d, 2 * r).T)
            t[i] = q.T.reshape(-1, 2, r)
            t[i - 1] = (t[i - 1].reshape(-1, d) @ m.T).reshape(-1, 2, len(m))
            self.center -= 1

    def _shift(self, forward):
        """Transport one edge site across the chain, preserving canonical form."""
        t = self.tensors
        self._move(0 if forward else self.n - 1)
        for i in (range(self.n - 1) if forward else reversed(range(self.n - 1))):
            block = _join(t[i : i + 2])[:, [0, 2, 1, 3], :]
            if forward:
                t[i], t[i + 1], loss = _split(block, self.cap)
            else:
                # Reverse the bond axes and the two physical legs for a left split.
                rev = block[:, [0, 2, 1, 3], :].transpose(2, 1, 0)
                u, v, loss = _split(rev, self.cap)
                t[i], t[i + 1] = v.transpose(2, 1, 0), u.transpose(2, 1, 0)
            self.seam_cut += loss
            self.swaps += 1
        self.center = self.n - 1 if forward else 0
        self.cut = (self.cut + (1 if forward else -1)) % self.n

    def _position(self, start, left, right):
        width = left + right + 3
        n = self.n
        if (start - self.cut) % n + width > n:
            # Two fixed cuts suffice for long rings in a forward/backward sweep.
            # On short rings the exact window start is always an admissible cut.
            for candidate in ((-1 - left) % n, (2 + right) % n, start):
                if (start - candidate) % n + width <= n:
                    break
            dist = (candidate - self.cut) % n
            for _ in range(min(dist, n - dist)):
                self._shift(dist <= n - dist)
            self._normalize()
        lo = (start - self.cut) % n
        self._move(min(max(lo, self.center), lo + width - 1))
        return lo

    def apply(self, center, left, right, gate_builder):
        """Apply an 8x8 turn for each buffer word. Return gate SVD loss."""
        if not all(isinstance(v, (int, np.integer)) for v in (center, left, right)):
            raise ValueError("integer center and widths required")
        w = 3 + left + right
        if min(left, right) < 0 or w > self.n:
            raise ValueError("the window must fit in the ring")
        lo = self._position((center - 1 - left) % self.n, left, right)
        region = _join(self.tensors[lo : lo + w])
        p = np.einsum("asb,asb->s", region, region)
        gate = np.asarray(gate_builder(p / p.sum()), dtype=float)
        nl, nr = 1 << left, 1 << right
        if gate.shape not in ((nl * nr, 8, 8), (8, 8)):
            raise ValueError("expected one 8x8 gate per buffer word or a shared 8x8 gate")
        dl, _, dr = region.shape
        y = region.reshape(dl, nl, 8, nr, dr).transpose(1, 3, 2, 0, 4)
        out = gate @ y.reshape(nl * nr, 8, dl * dr)
        out = out.reshape(nl, nr, 8, dl, dr).transpose(3, 0, 2, 1, 4).reshape(dl, -1, dr)
        loss = 0.0
        for i in range(lo, lo + w - 1):
            self.tensors[i], out, delta = _split(out, self.cap)
            loss += delta
        self.center = lo + w - 1
        self.tensors[self.center] = out
        self._normalize()
        self.gates += 1
        self.gate_cut += loss
        return loss

    def _marginal(self, start, width, linear):
        """Contract the exterior without relocating the cut or changing the state."""
        if not 1 <= width <= self.n:
            raise ValueError("invalid marginal width")
        i = (start - self.cut) % self.n
        j = i + width
        if not linear and j <= self.n and i <= self.center < j:
            x = _join(self.tensors[i:j])
            out = np.einsum("asb,asb->s", x, x)
        else:
            # Two possible storage intervals. The first one can straddle a
            # chain boundary, so emit physical digits in storage order first.
            env = np.ones((1, 1) if linear else (1, 1, 1))
            for site, a in enumerate(self.tensors):
                keep = (site - i) % self.n < width
                if linear:
                    env = (env @ a.reshape(len(a), -1)).reshape(-1, 2, a.shape[-1])
                    env = env.reshape(-1, a.shape[-1]) if keep else env.sum(axis=1)
                else:
                    u, v = a[:, 0], a[:, 1]
                    a0 = u.T @ env @ u
                    a1 = v.T @ env @ v
                    env = np.stack((a0, a1), axis=1).reshape(-1, *a0.shape[1:]) if keep else a0 + a1
            out = env.ravel()
            if j > self.n:
                out = out.reshape(1 << (j - self.n), -1).T.ravel()
        total = out.sum()
        if not np.isfinite(total) or total <= 0:
            raise ArithmeticError("nonpositive or nonfinite marginal normalization")
        return out / total

    def marginal(self, start, width):
        """Normalized probabilities from the squared amplitudes."""
        return self._marginal(start, width, False)

    def to_population_marginal(self, start, width):
        """Normalize the linear sum, for tensors representing populations."""
        return self._marginal(start, width, True)

    def dense(self):
        """Full signed amplitude in physical word order, for small tests only."""
        x = _join(self.tensors).ravel()
        return x.reshape(-1, 1 << self.cut).T.ravel() if self.cut else x

    def overlap(self, other):
        """Signed inner product in physical order, independent of storage cut."""
        if self.n != other.n:
            raise ValueError("different system sizes")
        offset = (self.cut - other.cut) % self.n
        rank = other.tensors[offset].shape[0]
        # Trace the unclosed bond of the shifted train once at the end.
        env = np.eye(rank)[:, None, :]
        for i, a in enumerate(self.tensors):
            b = other.tensors[(i + offset) % self.n]
            env = a[:, 0].T @ env @ b[:, 0] + a[:, 1].T @ env @ b[:, 1]
        return float(np.trace(env[:, 0, :]))
