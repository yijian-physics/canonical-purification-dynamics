"""Amplitude-only tensor evolution on a periodic binary SWSSB ring."""

from functools import lru_cache
import numpy as np

from .lift import apply_rotations, event, rotations, widths


@lru_cache(maxsize=128)
def _parities(size):
    if size == 1:
        return np.array([0], dtype=np.int8)
    smaller = _parities(size // 2)
    return np.r_[smaller, 1 - smaller]


def _initial(order, prep):
    n = len(order)
    cores, charges = [], [np.array([0], dtype=np.int8)]
    if prep == "uniform":
        for i in range(n):
            ql = charges[-1]
            qr = np.array([1] if i == n - 1 else [0, 1], dtype=np.int8)
            core = ((ql[:, None, None] ^ np.arange(2)[None, :, None]) == qr).astype(
                float
            )
            if i != n - 1:
                core /= np.sqrt(2)
            cores.append(core)
            charges.append(qr)
    elif prep == "pairs":
        if n % 2:
            raise ValueError("the disjoint pair preparation needs even size")
        open_pairs = []
        for site in order:
            idx = site // 2
            closing = idx in open_pairs
            next_open = sorted(set(open_pairs) ^ {idx})
            core = np.zeros((1 << len(open_pairs), 2, 1 << len(next_open)))
            for j in range(len(core)):
                bits = {pair: (j >> k) & 1 for k, pair in enumerate(open_pairs)}
                for s in (0, 1):
                    if closing and bits[idx] != s:
                        continue
                    bits[idx] = s
                    k = sum(bits[pair] << i for i, pair in enumerate(next_open))
                    core[j, s, k] = 1 if closing else 1 / np.sqrt(2)
            charges.append(_parities(1 << len(next_open)))
            cores.append(core)
            open_pairs = next_open
    else:
        raise ValueError("prep must be 'uniform' or 'pairs'")
    return cores, charges


def _charge_qr(mat, rowq, colq):
    """Thin QR on the allowed blocks; rows of R carry the returned charges."""
    pieces = []
    for q in (0, 1):
        i, j = np.flatnonzero(rowq == q), np.flatnonzero(colq == q)
        if len(i) and len(j):
            u, r = np.linalg.qr(mat[i[:, None], j], mode="reduced")
            pieces.append((q, i, j, u, r))
    rank = sum(len(x[-1]) for x in pieces)
    Q = np.zeros((len(rowq), rank))
    R = np.zeros((rank, len(colq)))
    charges = np.empty(rank, dtype=np.int8)
    start = 0
    for q, i, j, u, r in pieces:
        ends = np.arange(start, start + len(r))
        Q[i[:, None], ends] = u
        R[ends[:, None], j] = r
        charges[ends] = q
        start += len(r)
    return Q, R, charges


def _charge_split(block, ql, qr, cap):
    dl, size, dr = block.shape
    middle = block.reshape(2 * dl, -1)
    rowq = (ql[:, None] ^ _parities(2)).ravel()
    colq = (_parities(size // 2)[:, None] ^ qr).ravel()
    pieces = []
    for q in (0, 1):
        i, j = np.flatnonzero(rowq == q), np.flatnonzero(colq == q)
        if len(i) and len(j):
            piece = middle[i[:, None], j]
            try:
                u, s, v = np.linalg.svd(piece, full_matrices=False)
            except np.linalg.LinAlgError:
                if not np.isfinite(piece).all():
                    raise
                # Rare divide-and-conquer nonconvergence on finite, nearly
                # degenerate sector matrices. QR iteration uses a different driver.
                from scipy.linalg import svd

                u, s, v = svd(piece, full_matrices=False, lapack_driver="gesvd")
            pieces.append((q, i, j, u, s, v))
    vals = np.concatenate([p[-2] for p in pieces])
    idx = np.argsort(-vals, kind="stable")
    keep = max(1, min(cap, np.count_nonzero(vals > 1e-13 * vals[idx[0]])))
    discard = vals[idx[keep:]]
    lost = float(discard @ discard)
    mask = np.zeros(len(vals), dtype=bool)
    mask[idx[:keep]] = True
    Q = np.zeros((2 * dl, keep))
    rhs = np.zeros((keep, middle.shape[1]))
    charge = np.empty(keep, dtype=np.int8)
    offset = dest = 0
    for q, i, j, u, s, v in pieces:
        count = np.count_nonzero(mask[offset : offset + len(s)])
        ends = np.arange(dest, dest + count)
        Q[i[:, None], ends] = u[:, :count]
        rhs[ends[:, None], j] = s[:count, None] * v[:count]
        charge[ends] = q
        dest += count
        offset += len(s)
    return Q.reshape(dl, 2, keep), rhs.reshape(keep, size // 2, dr), charge, lost


@lru_cache(maxsize=4096)
def _geometry(order, start, width):
    n = len(order)
    sites = [(start + j) % n for j in range(width)]
    index = {site: j for j, site in enumerate(order)}
    pos = [index[j] for j in sites]
    lo, hi = min(pos), max(pos) + 1
    used = set(pos)
    perm = [0] + [1 + v - lo for v in pos]
    perm += [1 + j - lo for j in range(lo, hi) if j not in used] + [hi - lo + 1]
    return lo, hi, tuple(perm), tuple(np.argsort(perm))


@lru_cache(maxsize=512)
def _minimum_cuts(n, left, right, start):
    """Least edge-site movement, then least relocations, for the symmetric sweep.

    A circular distance transform over candidate cuts takes O(n) per gate.
    Backtracking gives the physical cut for each gate in the original order.
    """
    width = left + 3 + right
    centers = (*range(n), *reversed(range(n)))
    idx = np.arange(n)
    unit = len(centers) + 1
    inf = unit * unit * (n + 2)
    history = np.full((len(centers) + 1, n), inf, dtype=np.int64)
    history[0, start] = 0
    line = unit * np.arange(3 * n)
    for k, j in enumerate(centers):
        cost = history[k]
        triple = np.tile(cost, 3)
        fwd = np.minimum.accumulate(triple - line) + line
        rev = np.minimum.accumulate((triple + line)[::-1])[::-1] - line
        move = np.minimum(fwd[n : 2 * n], rev[n : 2 * n]) + 1
        legal = (j - 1 - left - idx) % n + width <= n
        history[k + 1] = np.where(legal, np.minimum(cost, move), inf)
    end = int(np.argmin(history[-1]))
    result = []
    for k in reversed(range(len(centers))):
        result.append(end)
        dist = abs(idx - end)
        prev = history[k] + unit * np.minimum(dist, n - dist) + (idx != end)
        end = int(np.argmin(prev))
    return tuple(reversed(result))


class ConditionalRing:
    """Signed real root in a parity-conserving open MPS on the periodic lattice.

    Folded storage [0,N-1,1,N-2,...] bounds the storage span of a w-site
    physical window by 2w-1 for every periodic gate. Only the current signed
    amplitude is used to fit the rotations. All truncations preserve parity.
    """

    def __init__(
        self,
        n,
        cap,
        prep="uniform",
        layout="folded",
        seam_factor=1,
        clock=event,
        seam_policy="fixed",
    ):
        if (
            n < 3
            or cap < 1
            or layout not in ("folded", "natural", "moving", "stream", "contracted")
        ):
            raise ValueError("invalid ring size, bond cap or tensor layout")
        if not isinstance(seam_factor, (int, np.integer)) or seam_factor < 1:
            raise ValueError("expected a positive integer seam work factor")
        if seam_policy not in ("fixed", "minimum"):
            raise ValueError("unknown seam policy")
        self.seam_policy = seam_policy
        self.seam_factor = seam_factor
        self.seam_round = 0.0
        self.clock = clock
        self.n, self.max_bond, self.layout = n, cap, layout
        self.order = (
            tuple(i // 2 if i % 2 == 0 else n - 1 - i // 2 for i in range(n))
            if layout == "folded"
            else tuple(range(n))
        )
        self.tensors, self.q = _initial(self.order, prep)
        self.center = n - 1
        self.gates = self.identities = 0
        self.gate_cut = self.seam_cut = 0.0
        self.swaps = self.stream_passes = 0
        self.range_loss = self.central_discard = 0.0
        self._stream_rng = (
            np.random.default_rng(4109) if layout in ("stream", "contracted") else None
        )
        self.move_center(0)
        if self.bond_dimension() > cap:
            raise ValueError(
                "bond cap cannot store the chosen initial state in this layout"
            )

    def bond_dimension(self):
        return max(core.shape[-1] for core in self.tensors)

    def move_center(self, target):
        while self.center < target:
            j = self.center
            a = self.tensors[j]
            left, _, right = a.shape
            rowq = (self.q[j][:, None] ^ _parities(2)).ravel()
            u, r, self.q[j + 1] = _charge_qr(
                a.reshape(2 * left, right), rowq, self.q[j + 1]
            )
            self.tensors[j] = u.reshape(left, 2, -1)
            self.tensors[j + 1] = np.tensordot(r, self.tensors[j + 1], axes=(1, 0))
            self.center += 1
        while self.center > target:
            j = self.center
            a = self.tensors[j]
            left, _, right = a.shape
            rowq = (_parities(2)[:, None] ^ self.q[j + 1]).ravel()
            u, r, self.q[j] = _charge_qr(a.reshape(left, 2 * right).T, rowq, self.q[j])
            self.tensors[j] = u.T.reshape(-1, 2, right)
            self.tensors[j - 1] = self.tensors[j - 1] @ r.T
            self.center -= 1

    def _block(self, lo, hi):
        self.move_center(min(max(lo, self.center), hi - 1))
        block = self.tensors[lo]
        for t in self.tensors[lo + 1 : hi]:
            block = (block @ t.reshape(len(t), -1)).reshape(len(block), -1, t.shape[-1])
        return block

    def marginal(self, start, width):
        """Physical probabilities on a cyclic interval; only the center gauge moves.

        Meet the left and right double-layer contractions at the median observed
        site. Each half retains at most 2**ceil(width/2) bond density matrices.
        The entire physical marginal requires only one final matrix product.
        """
        if not 1 <= width <= self.n:
            raise ValueError("invalid physical marginal width")
        sites = [(start + j) % self.n for j in range(width)]
        positions = sorted((self.order.index(s), i) for i, s in enumerate(sites))
        observed = {k for k, _ in positions}
        lo, hi = positions[0][0], positions[-1][0] + 1
        cut = positions[width // 2][0]
        self.move_center(min(max(self.center, lo), hi - 1))
        l = np.eye(len(self.q[lo]))[None]
        for j in range(lo, cut):
            a = self.tensors[j]
            branches = [a[:, s, :].T @ l @ a[:, s, :] for s in (0, 1)]
            if j in observed:
                l = np.stack(branches, axis=1).reshape(-1, a.shape[-1], a.shape[-1])
            else:
                l = branches[0] + branches[1]
        r = np.eye(len(self.q[hi]))[None]
        for j in reversed(range(cut, hi)):
            a = self.tensors[j]
            branches = [a[:, s, :] @ r @ a[:, s, :].T for s in (0, 1)]
            r = np.concatenate(branches) if j in observed else branches[0] + branches[1]
        p = l.reshape(len(l), -1) @ r.reshape(len(r), -1).T
        perm = np.argsort([i for _, i in positions])
        return np.maximum(p.reshape((2,) * width).transpose(perm).ravel(), 0.0)

    def _split(self, lo, hi, block):
        for j in range(lo, hi - 1):
            self.tensors[j], block, self.q[j + 1], lost = _charge_split(
                block, self.q[j], self.q[hi], self.max_bond
            )
            self.gate_cut += lost
        self.center = hi - 1
        self.tensors[self.center] = block / np.linalg.norm(block)

    def _shift_one(self, forward, cap=None):
        """Move one edge site across the chain with two-site charge-block SWAPs."""
        cap = self.max_bond if cap is None else cap
        n = self.n
        self.move_center(0 if forward else n - 1)
        positions = range(n - 1) if forward else range(n - 2, -1, -1)
        for i in positions:
            a, b = self.tensors[i : i + 2]
            frame = (a @ b.reshape(len(b), -1)).reshape(len(a), 2, 2, b.shape[2])
            if forward:
                swap = frame.transpose(0, 2, 1, 3).reshape(len(a), 4, b.shape[2])
                u, v, q, lost = _charge_split(swap, self.q[i], self.q[i + 2], cap)
                self.tensors[i : i + 2] = [u, v]
            else:
                # Reverse the swapped block to split right-to-left. The physical
                # bits are back in their original order inside the reversed frame.
                swap = frame.transpose(3, 1, 2, 0).reshape(b.shape[2], 4, len(a))
                u, v, q, lost = _charge_split(swap, self.q[i + 2], self.q[i], cap)
                self.tensors[i : i + 2] = [v.transpose(2, 1, 0), u.transpose(2, 1, 0)]
            self.q[i + 1] = q
            self.seam_cut += lost
            self.swaps += 1
        self.center = n - 1 if forward else 0
        self.tensors[self.center] /= np.linalg.norm(self.tensors[self.center])
        self.order = (
            self.order[1:] + self.order[:1]
            if forward
            else self.order[-1:] + self.order[:-1]
        )

    def _relocate(self, start, width):
        """Alternate nearby cuts so wrap gates also fit a contiguous physical block."""
        n = self.n
        if (start - self.order[0]) % n + width <= n:
            return
        for candidate in (0, width % n, start):
            if (start - candidate) % n + width <= n:
                break
        self._move_cut(candidate)

    def _move_cut(self, candidate):
        n = self.n
        moves = (candidate - self.order[0]) % n
        if not moves:
            return
        forward = moves <= n // 2
        for _ in range(moves if forward else n - moves):
            self._shift_one(forward, self.seam_factor * self.max_bond)
        if self.seam_factor > 1 and self.bond_dimension() > self.max_bond:
            # A single TT-SVD restores the regular cap after all site moves.
            self.move_center(0)
            for j in range(n - 1):
                a, b = self.tensors[j : j + 2]
                pair = (a @ b.reshape(len(b), -1)).reshape(len(a), 4, b.shape[2])
                u, v, q, lost = _charge_split(
                    pair, self.q[j], self.q[j + 2], self.max_bond
                )
                self.tensors[j : j + 2] = [u, v]
                self.q[j + 1] = q
                self.seam_cut += lost
                self.seam_round += lost
            self.center = n - 1
            self.tensors[-1] /= np.linalg.norm(self.tensors[-1])

    def update(self, center, h, alpha, buffer):
        left, right = widths(buffer)
        width = left + 3 + right
        if width > self.n:
            raise ValueError("support and buffers exceed the ring")
        start = (center - 1 - left) % self.n
        if self.layout in ("moving", "stream", "contracted"):
            self._relocate(start, width)
        if self.layout in ("stream", "contracted") and left >= 2 and right >= 2:
            from .stream import update

            update(self, start, left, right, self.clock(alpha, h))
            return
        lo, hi, perm, inv = _geometry(self.order, start, width)
        span = hi - lo
        if span > 20 and span > 2 * width:
            raise ValueError("use folded storage for bounded windows on large rings")
        block = self._block(lo, hi)
        dl, _, dr = block.shape
        data = (
            block.reshape((dl,) + (2,) * span + (dr,))
            .transpose(perm)
            .reshape(dl, 1 << width, -1)
        )
        probability = np.einsum("asb,asb->s", data, data)
        rotate = rotations(probability, self.clock(alpha, h), left, right)
        self.gates += 1
        if np.max(np.abs(rotate - np.eye(8))) < 8e-15:
            self.identities += 1
            return
        data = apply_rotations(data, rotate, left, right)
        updated = (
            data.reshape((dl,) + (2,) * span + (dr,))
            .transpose(inv)
            .reshape(block.shape)
        )
        self._split(lo, hi, updated)

    def step(self, alpha, h, buffer):
        """Advance one symmetric product-formula interval from the current root."""
        centers = (*range(self.n), *reversed(range(self.n)))
        if self.seam_policy == "minimum" and self.layout in (
            "moving",
            "stream",
            "contracted",
        ):
            left, right = widths(buffer)
            if left + 3 + right > self.n:
                raise ValueError("support and buffers exceed the ring")
            for center, cut in zip(
                centers, _minimum_cuts(self.n, left, right, self.order[0])
            ):
                self._move_cut(cut)
                self.update(center, h / 2, alpha, buffer)
        else:
            for center in centers:
                self.update(center, h / 2, alpha, buffer)

    def dense(self):
        data = self.tensors[0][0]
        for t in self.tensors[1:]:
            data = (data @ t.reshape(len(t), -1)).reshape(-1, t.shape[-1])
        return data.reshape((2,) * self.n).transpose(np.argsort(self.order)).ravel()
