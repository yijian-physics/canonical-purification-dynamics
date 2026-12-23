"""Low-memory central Schmidt projection for a wide buffer-controlled gate."""

import numpy as np
from .lift import rotations
from .tensor import _charge_split, _parities


def _block(cores):
    block = cores[0]
    for core in cores[1:]:
        block = (block @ core.reshape(len(core), -1)).reshape(
            len(block), -1, core.shape[2]
        )
    return block


class _RotatedWindow:
    """Iterate rows of the exact updated amplitude M[(l,bL),(s,bR,r)]."""

    def __init__(self, cores, left, turn):
        self.L = _block(cores[:left])
        self.C = _block(cores[left : left + 3])
        self.R = _block(cores[left + 3 :])
        self.dl, self.nl, _ = self.L.shape
        _, self.nr, self.dr = self.R.shape
        self.turn = turn.reshape(self.nl, self.nr, 8, 8)
        self.rows = self.dl * self.nl
        self.cols = 8 * self.nr * self.dr
        # Bound the temporary input, output and reordered row tiles independently
        # of the full left window. Each tile holds complete physical support.
        self.batch = min(self.nl, max(1, 2**20 // (8 * self.dl * self.cols)))

    def tiles(self):
        a, b, c = self.L, self.C, self.R
        for lo in range(0, self.nl, self.batch):
            hi = min(lo + self.batch, self.nl)
            width = hi - lo
            lc = (a[:, lo:hi, :] @ b.reshape(len(b), -1)).reshape(
                self.dl * width, 8, -1
            )
            before = (lc @ c.reshape(len(c), -1)).reshape(
                self.dl, width, 8, self.nr, self.dr
            )
            arranged = before.transpose(1, 3, 2, 0, 4).reshape(width, self.nr, 8, -1)
            after = self.turn[lo:hi] @ arranged
            data = after.reshape(width, self.nr, 8, self.dl, self.dr).transpose(
                3, 0, 2, 1, 4
            )
            rows = (np.arange(self.dl)[:, None] * self.nl + np.arange(lo, hi)).ravel()
            yield rows, data.reshape(self.dl * width, self.cols)

    def right_action(self, omega):
        y = np.empty((self.rows, omega.shape[1]))
        for i, a in self.tiles():
            y[i] = a @ omega
        return y

    def left_action(self, basis):
        z = np.zeros((basis.shape[1], self.cols))
        for i, a in self.tiles():
            z += basis[i].T @ a
        return z


class _ContractedWindow(_RotatedWindow):
    """Apply the same central matrix via the physical coefficients and half-window factors."""

    def __init__(self, cores, left, turn):
        super().__init__(cores, left, turn)
        self.coefficient = self.turn.transpose(0, 3, 1, 2).reshape(
            self.nl * 8, self.nr * 8
        )
        self._rdim = self.R.shape[0]

    def _left_tiles(self, k):
        lc = self.C.reshape(len(self.C), -1)
        # Temporary tensors carry one buffer side with projected Schmidt panels.
        size = max(1, min(self.nl, 2**20 // (8 * 8 * self._rdim * max(self.dl, k))))
        for lo in range(0, self.nl, size):
            end = min(self.nl, lo + size)
            shape = self.L[:, lo:end, :].transpose(1, 0, 2) @ lc
            yield slice(lo, end), self.coefficient[lo * 8 : end * 8], shape

    def right_action(self, omega):
        k = omega.shape[1]
        r = self.R.transpose(1, 0, 2)
        om = omega.reshape(8, self.nr, self.dr, k).transpose(1, 0, 2, 3)
        z = (r[:, None] @ om).reshape(8 * self.nr, self._rdim * k)
        y = np.empty((self.dl, self.nl, k))
        for sel, u, lc in self._left_tiles(k):
            pulled = (u @ z).reshape(len(lc), 8 * self._rdim, k)
            y[:, sel, :] = (lc @ pulled).transpose(1, 0, 2)
        return y.reshape(self.rows, k)

    def left_action(self, basis):
        k = basis.shape[1]
        q = basis.reshape(self.dl, self.nl, k).transpose(1, 0, 2)
        z = np.zeros((8 * self.nr, self._rdim * k))
        for sel, u, lc in self._left_tiles(k):
            local = (lc.transpose(0, 2, 1) @ q[sel]).reshape(
                len(lc) * 8, self._rdim * k
            )
            z += u.T @ local
        r = self.R.transpose(1, 2, 0)
        result = r[:, None] @ z.reshape(self.nr, 8, self._rdim, k)
        return result.transpose(3, 1, 0, 2).reshape(k, self.cols)


def _orthogonal(y, rq, cq, cap):
    ranks = [
        min(cap, np.count_nonzero(rq == q), np.count_nonzero(cq == q)) for q in (0, 1)
    ]
    basis = np.zeros((len(rq), sum(ranks)))
    qs = np.repeat([0, 1], ranks)
    for q, rank in enumerate(ranks):
        if rank:
            i, j = np.flatnonzero(rq == q), np.flatnonzero(qs == q)
            basis[i[:, None], j] = np.linalg.qr(y[i, :rank], mode="reduced")[0]
    return basis, qs


def _schmidt(window, rq, cq, cap, rng):
    """Randomized range finder with oversampling and conditional subspace iteration."""
    oversampled = cap + 8
    omega = rng.standard_normal((window.cols, min(oversampled, window.rows)))
    y = window.right_action(omega)
    basis, qs = _orthogonal(y, rq, cq, oversampled)
    proj = window.left_action(basis)
    # Normalize in each charge space before applying M M^T again. Only
    # unresolved ranges need the two extra tiled passes.
    range_loss = max(0.0, 1.0 - float(np.vdot(proj, proj)))
    passes = 2
    if range_loss > 1e-12:
        panel = np.zeros((window.cols, max(np.count_nonzero(qs == q) for q in (0, 1))))
        for q in (0, 1):
            ids = np.flatnonzero(cq == q)
            cols = np.flatnonzero(qs == q)
            if len(cols):
                panel[ids, : len(cols)] = np.linalg.qr(
                    proj[cols[:, None], ids].T, mode="reduced"
                )[0]
        basis, qs = _orthogonal(window.right_action(panel), rq, cq, oversampled)
        proj = window.left_action(basis)
        range_loss = max(0.0, 1.0 - float(np.vdot(proj, proj)))
        passes += 2
    parts = []
    for q in (0, 1):
        rows, cols = np.flatnonzero(qs == q), np.flatnonzero(cq == q)
        if len(rows) and len(cols):
            u, s, v = np.linalg.svd(proj[rows[:, None], cols], full_matrices=False)
            parts.append((q, rows, cols, u, s, v))
    values = np.concatenate([p[-2] for p in parts])
    ix = np.argsort(-values, kind="stable")
    keep = max(1, min(cap, np.sum(values > 1e-13 * values[ix[0]])))
    mask = np.zeros(len(values), bool)
    mask[ix[:keep]] = True
    left = np.zeros((window.rows, keep))
    right = np.zeros((keep, window.cols))
    charges = np.empty(keep, dtype=np.int8)
    n = k = 0
    for q, i, j, u, s, v in parts:
        count = np.count_nonzero(mask[n : n + len(s)])
        dst = np.arange(k, k + count)
        left[:, dst] = (basis[:, i] @ u[:, :count]) * s[:count]
        right[dst[:, None], j] = v[:count]
        charges[dst] = q
        k += count
        n += len(s)
    drop = float(values[ix[keep:]] @ values[ix[keep:]])
    return left, right, charges, range_loss, drop, passes


def update(state, start, left, right, channel):
    """Compute and apply the rotation using only complete half-window row tiles."""
    width = left + 3 + right
    lo = (start - state.order[0]) % state.n
    hi = lo + width
    prob = state.marginal(start, width)
    u = rotations(prob, channel, left, right)
    state.gates += 1
    if np.max(abs(u - np.eye(8))) < 8e-15:
        state.identities += 1
        return
    maker = _ContractedWindow if state.layout == "contracted" else _RotatedWindow
    window = maker(state.tensors[lo:hi], left, u)
    rq = (state.q[lo][:, None] ^ _parities(window.nl)).ravel()
    cq = (_parities(8 * window.nr)[:, None] ^ state.q[hi]).ravel()
    a, b, q, rangeloss, drop, passes = _schmidt(
        window, rq, cq, state.max_bond, state._stream_rng
    )
    state.range_loss += rangeloss
    state.central_discard += drop
    state.gate_cut += rangeloss + drop
    state.stream_passes += passes
    tr = a.reshape(window.dl, window.nl, len(q))
    for j in range(lo, lo + left):
        state.tensors[j], tr, state.q[j + 1], loss = _charge_split(
            tr, state.q[j], q, state.max_bond
        )
        state.gate_cut += loss
    rhs = (tr[:, 0, :] @ b).reshape(len(tr), 8 * window.nr, window.dr)
    state._split(lo + left, hi, rhs)
