"""Workspace-bounded projection of a factored Liouvillian on a two-site frame.

All sizes here are counts of complex128 elements. Keep only closed suffix
environments. Recreate the two open sites together and sum disjoint slabs
of the outgoing virtual index of the second root. The source and frame can
be based at different roots, as in a finite-channel Newton correction.
"""

import numpy as np


class _Arm:
    def __init__(self, a, w, f):
        self.a, self.w, self.f = a, w, f
        l, _, d = a.shape
        g, _, _, h = w.shape
        self.out = 4 * f * h * d
        self.pool = max(4 * f * g * l, 4 * f * g * d, self.out)
        # Packed first (full) root, second (sliced) root and generator.
        self.fixed = 2 * a.size + w.size

    def pack(self):
        l, _, d = self.a.shape
        g, _, _, h = self.w.shape
        a = self.a.reshape(l, 2, 2, d)
        self.first = np.ascontiguousarray(a.transpose(0, 2, 1, 3), complex).reshape(2 * l, 2 * d)
        self.second = np.empty(self.a.size, complex)
        self.op = np.ascontiguousarray(self.w.transpose(1, 3, 0, 2), complex).reshape(4 * h, 4 * g)

    def tile(self, env, start, k, buf, dest=None):
        """Exact analogue of squared_tile with root2's last index restricted."""
        f, g, l, _ = env.shape
        d, h = self.a.shape[-1], self.w.shape[-1]
        u, v = buf[: self.pool * k], buf[self.pool * k : 2 * self.pool * k]
        right = self.second[: 4 * l * k].reshape(l, 4, k)
        right[:] = self.a[:, :, start : start + k]
        # env[f,g,l,m] a[m,s,j,k] -> [f,g,l,s,j,k]
        size = 4 * f * g * l * k
        np.matmul(env.reshape(-1, l), right.reshape(l, -1), out=u[:size].reshape(-1, 4 * k))
        t = v[:size].reshape(f, g, 2, k, l, 2)
        t[:] = u[:size].reshape(f, g, l, 2, 2, k).transpose(0, 1, 4, 5, 2, 3)
        # Contract l,s against a[l,i,s,d], then (g,i,j) against the generator.
        size = 4 * f * g * d * k
        np.matmul(t.reshape(-1, 2 * l), self.first, out=u[:size].reshape(-1, 2 * d))
        t = v[:size].reshape(g, 2, 2, f, d, k)
        t[:] = u[:size].reshape(f, g, 2, k, 2, d).transpose(1, 4, 2, 0, 5, 3)
        size = self.out * k
        np.matmul(self.op, t.reshape(4 * g, -1), out=u[:size].reshape(4 * h, -1))
        if dest is None:
            dest = v
        y = dest[:size].reshape(f, 4, h, d, k)
        y[:] = u[:size].reshape(4, h, f, d, k).transpose(2, 0, 1, 3, 4)
        return y.reshape(4 * f, -1)


def _step(left, before, basis, width, other=None, after=None, complement=None, coords=None):
    left.pack()
    f = left.f
    d, h = left.a.shape[-1], left.w.shape[-1]
    if other is not None:
        other.pack()
        local = np.zeros((4 * f, 4 * other.f), complex)
        product = np.empty_like(local)
    if basis is not None:
        m = np.conjugate(basis.reshape(4 * f, -1), dtype=complex).T
        result = np.empty((m.shape[0], h, d, d), complex)
        closed = np.empty((m.shape[0], h * d * width), complex)
    else:
        result = None
    work = np.empty(2 * max(left.pool, other.pool if other else 0) * width, complex)
    first = np.empty(left.out * width, complex) if other else None
    for start in range(0, d, width):
        k = min(width, d - start)
        l = left.tile(before, start, k, work, first)
        if basis is not None:
            cur = closed[:, : h * d * k]
            np.matmul(m, l, out=cur)
            result[:, :, :, start : start + k] = cur.reshape(len(cur), h, d, k)
        if other is not None and complement.shape[1]:
            r = other.tile(after, start, k, work)
            np.matmul(l, r.T, out=product)
            local.reshape(4 * f, 4, other.f)[:] += product.reshape(4 * f, other.f, 4).transpose(
                0, 2, 1
            )
    if other is not None:
        np.matmul(
            complement.conj().T, local, out=coords.reshape(complement.shape[1], local.shape[1])
        )
    return result


def project(x, space, source, info=None, limit=6_000_000, check=None):
    """Return the signed projected source. Budget includes closed checkpoints.

    Excludes immutable inputs, returned coordinates, allocator/BLAS internals.
    Poll an optional wall-time guard at each site or checkpoint reconstruction.
    """
    f, ws, n = space.frame, source.cores, x.n
    if f.n != n or len(ws) != n or f.width != 2:
        raise ValueError("incompatible two-site frame or generator")
    if info is None:
        info = {}
    for name in ("calls", "peak", "cache", "recompute", "slices"):
        info.setdefault("stream_" + name, 0)
    info["stream_calls"] += 1
    prefix = np.ones((1, 1, 1, 1), complex)
    cache = {n: np.ones_like(prefix)}
    out = np.empty(f.dimension, complex)
    reached = n

    def plan(site, left, basis, right=None, complement=None):
        if check:
            check()
        d, h = left.a.shape[-1], left.w.shape[-1]
        fixed = left.fixed + prefix.size
        per = 2 * left.pool
        if right:
            fixed += right.fixed + 2 * 16 * left.f * right.f + complement.size
            per = 2 * max(left.pool, right.pool) + left.out
        if basis is not None:
            q = basis.size // (4 * left.f)
            fixed += 2 * basis.size + q * h * d * d
            per += q * h * d
        saved = sum(a.size for a in cache.values())
        # Keep the nearest necessary suffix and the scalar boundary. Drop
        # checkpoints with small recomputation value per stored element.
        while fixed + saved + per * max(1, d // 4) > limit:
            indices = sorted(cache)
            if len(indices) <= 2:
                break
            i = min(
                range(1, len(indices) - 1),
                key=lambda i: (
                    (indices[i] - indices[i - 1])
                    * (indices[i + 1] - indices[i])
                    / cache[indices[i]].size
                ),
            )
            saved -= cache.pop(indices[i]).size
        width = min(d, (limit - fixed - saved) // per)
        if width < 1:
            raise ArithmeticError("source workspace limit")
        peak = fixed + saved + width * per
        if peak > info["stream_peak"]:
            info["stream_peak"] = peak
            info["stream_peak_site"] = site
            info["stream_peak_width"] = width
            info["stream_peak_rank"] = d
        info["stream_cache"] = max(info["stream_cache"], saved)
        info["stream_slices"] += (d + width - 1) // width
        return width

    def backward(i):
        return _Arm(x.tensors[i].transpose(2, 1, 0), ws[i].transpose(3, 1, 2, 0), f.ranks[i + 1])

    for j, q in enumerate(f.complements):
        for i in range(min(cache) - 1, j + 1, -1):
            arm = backward(i)
            basis = f.right.tensors[i].transpose(2, 1, 0)
            width = plan(i, arm, basis)
            cache[i] = _step(arm, cache[i + 1], basis, width)
            del arm
            info["stream_recompute"] += int(i >= reached)
            reached = min(i, reached)
        left = _Arm(x.tensors[j], ws[j], f.ranks[j])
        right = backward(j + 1)
        basis = f.left.tensors[j] if j < n - 2 else None
        width = plan(j, left, basis, right, q)
        prefix = _step(
            left,
            prefix,
            basis,
            width,
            right,
            cache.pop(j + 2),
            q,
            out[f.offsets[j] : f.offsets[j + 1]],
        )
        del left, right
    return space.restrict(out)
