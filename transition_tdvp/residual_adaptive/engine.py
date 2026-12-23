"""Two-block physical charts. Operands are supplied spin matrices, never scoring data."""

import numpy as np
from scipy import sparse
from scipy.linalg import eigh, svd, qr
from functools import lru_cache
from ..noncommuting_drive.protocol import decode

norm = np.linalg.norm
P = np.array([[1, 0, 0, 1], [0, 1, 1, 0], [0, -1j, 1j, 0], [1, 0, 0, -1]], complex) / np.sqrt(2)
adj = lambda a: a.conj().T


def sym(x):
    return (x + adj(x)) * 0.5


def square(x):
    return x @ adj(x)


def pauli(x, n):
    u = x.reshape((2,) * (2 * n)).transpose([j for i in range(n) for j in (i, i + n)])
    for _ in range(n):
        u = (P.conj() @ u.reshape(4, -1)).T.copy()
    return u.real.reshape((4,) * n).copy()


def physical(x):
    n = x.ndim
    for _ in range(n):
        x = (P.T @ x.reshape(4, -1)).T.copy()
    return (
        x.reshape((2,) * (2 * n))
        .transpose([*range(0, 2 * n, 2), *range(1, 2 * n, 2)])
        .reshape(2**n, -1)
    )


def fit(a, b, left, w):
    """Orthogonal update in the occupied plus proposed span, identity on its complement."""
    idx = tuple(range(left, left + w))
    order = idx + tuple(i for i in range(a.ndim) if i not in idx)
    x, y = [t.transpose(order).reshape(4**w, -1) for t in (a, b)]
    if len(x) > 2 * x.shape[1]:
        q, r = qr(np.column_stack((x, y)), mode="economic", check_finite=False)
        c, d = np.hsplit(r, 2)
    else:
        q = None
        c, d = x, y
    h = d @ c.T
    h.flat[:: len(h) + 1] += 1e-14
    u, _, vh = svd(h, check_finite=False)
    o = u @ vh
    t = o @ c
    z = t if q is None else x + q @ (t - c)
    meta = dict(
        width=w,
        left=left,
        rank=len(o),
        unitarity=float(norm(o.T @ o - np.eye(len(o)))),
        fit=float(norm(z - y)),
        norm_drift=float(abs(norm(z) - norm(x))),
    )
    return z.reshape(a.shape).transpose(np.argsort(order)), meta


def lift(x, target, n, j, tol, cap):
    a, b = pauli(x, n), pauli(target, n)
    tries = []
    best = np.inf
    for w in sorted(set(min(n, cap, k) for k in [3, 6, 7, 8, n])):
        left = min(max(j - (w - 3) // 2, 0), n - w)
        z, m = fit(a, b, left, w)
        tries.append(m)
        if m["fit"] < best:
            answer, choice, best = z, m, m["fit"]
        if best <= tol:
            break
    return physical(answer), dict(**choice, fits=tries)


def schmidt(x, n, tol):
    m = pauli(x, n).reshape(4 ** (n // 2), -1)
    u, s, v = svd(m, check_finite=False)
    r = max(1, len(s) - int(np.count_nonzero(np.cumsum(s[::-1] ** 2) <= tol**2)))
    cores = u[:, :r].copy(), (s[:r, None] * v[:r]) / norm(s[:r])
    return cores, dict(
        chi=r, work=len(s), discard=float(s[r:] @ s[r:]), stored=sum(t.nbytes for t in cores)
    )


def unpack(cores, n):
    return physical((cores[0] @ cores[1]).reshape((4,) * n))


def pack_defect(d):
    # Block floating point. Real and imaginary mantissas share a scale per physical row.
    raw = np.ascontiguousarray(d).view(np.float64)
    scale = np.maximum(abs(raw).max(axis=1, keepdims=True), 1e-30) / 32767
    return np.rint(raw / scale).astype(np.int16), scale


def unpack_defect(pair):
    return sym((pair[0] * pair[1]).view(np.complex128))


@lru_cache(64)
def embed(n, j, key):
    return sparse.kron(
        sparse.eye(2**j),
        sparse.kron(np.frombuffer(key, complex).reshape(8, 8), sparse.eye(2 ** (n - j - 3))),
        format="csr",
    )


def unitary(e):
    if e["op"] == "kick":
        return np.asarray(decode(e["U"]), complex)
    a = np.array([[0, 1], [1, 0]])
    return np.kron(np.kron(a, np.eye(2)), a).astype(complex)


def conjugate(n, e):
    u = unitary(e)
    assert norm(adj(u) @ u - np.eye(len(u))) < 1e-11
    op = embed(n, e["j"], u.tobytes())
    return lambda x: (op.conj() @ (op @ x).T).T


def compatible(a, b):
    if a["op"] != "bath" or b["op"] != "bath" or a["j"] != b["j"]:
        return False
    x, y = unitary(a), unitary(b)
    return np.allclose(x, y, rtol=0, atol=1e-14) and norm(x @ x - np.eye(len(x))) < 1e-13


def compose(q, p):
    return q + p - 2 * p * q


def half(e):
    if not compatible(e, e) or e["q"] > 0.5:
        return None
    q = e["q"] / (1 + np.sqrt(1 - 2 * e["q"]))
    return dict(e, q=q)


def groups(events, mode):
    # Each pair is (original output index, cumulative physical operation).
    result = []
    for i, e in enumerate(events, 1):
        if result and mode != "raw" and compatible(result[-1][-1][1], e):
            prev = result[-1][-1][1]
            result[-1].append((i, dict(e, q=compose(prev["q"], e["q"]))))
        else:
            result.append([(i, e)])
    return [g[-1:] for g in result] if mode == "end" else result


def direction(x, r, method, tol):
    s, v = eigh(sym(x), driver="evd", check_finite=False)
    h = adj(v) @ r @ v
    p = np.abs(s)
    # Continuation from positive modes. Regularize new directions using their forcing.
    f = np.sqrt(np.maximum(0, h.diagonal().real))
    a = np.maximum(np.maximum(p, 0.52 * f), 4e-4)
    den = a[:, None] + a[None, :]
    if method == "lift":
        step = h * den / (2 * (a[None, :] ** 2 + a[:, None] ** 2 + (tol * 0.05) ** 2))
        active = h.size
    else:
        step = h / np.maximum(den, tol * 0.05)
        # Orthogonal Galerkin basis: eigenprojectors and real/imaginary Hermitian pairs.
        z = abs(step)
        cut = max(tol * 0.2 / len(s), float(np.partition(z.ravel(), z.size // 2)[z.size // 2]))
        active = int((z > cut).sum())
        step[z <= cut] = 0.0
    # Include diagonal modes in the projected tangent for a one-sided branch penalty.
    if method != "lift":
        active += int((z.diagonal() <= cut).sum())
    step[np.diag_indices(len(s))] -= np.minimum(0.0, s)
    u = sym(v @ step @ adj(v))
    return u, dict(
        active=active,
        min_mode=float(s[0]),
        weak=float(norm(step[p < 1.0e-4])),
        step=float(norm(u)),
        linear=float(norm(h - (s[:, None] + s[None, :]) * step)),
    )


class Solver:
    def __init__(
        self, y, method, total, feedback=True, cap=100, tight=1.0, adapt=True, tolerance=0.01
    ):
        self.method, self.cap, self.feedback, self.adapt = method, cap, feedback, adapt
        self.n = len(y).bit_length() - 1
        self.total = total
        self.base = tolerance * tight

        self.initial, self.meta = schmidt(y, self.n, self.budget(0) * 0.12)
        z = unpack(self.initial, self.n)
        r = square(y) - square(z)
        self.start = (self.initial, pack_defect(r))
        self.meta.update(compression=float(norm(z - y)), defect=float(norm(r)))

    def budget(self, i):
        return self.base / max(9.0, (max(1, self.total - i) ** 0.5 + 2))

    def proposal(self, state, e, i, factor):
        n = self.n
        y = unpack(state[0], n)
        d = unpack_defect(state[1])
        tr = conjugate(n, e)
        qy = square(y)
        kick = e["op"] == "kick"
        p = e.get("q", 1.0)
        r = p * (tr(qy) - qy)
        prior = (1 - p) * d + p * tr(d)
        goal = qy + r + (prior if self.feedback else 0.0)
        x = tr(y) if kick else y
        tol = self.budget(i) * factor
        it = []
        stop = "direct"
        if not kick and self.feedback and norm(goal - qy) < tol * 0.046:
            pair = pack_defect(prior + r)
            m = dict(
                chi=len(state[0][1]),
                work=len(state[0][1]),
                discard=0.0,
                stored=sum(t.nbytes for t in state[0]),
                it=[],
                reason="carry",
                defect=float(norm(prior + r)),
                local=float(norm(r)),
                rounding=float(norm(unpack_defect(pair) - prior - r)),
                feedback_bytes=sum(t.nbytes for t in pair),
                tol=tol,
                compression=0.0,
                herm=float(norm(y - adj(y))),
                normal=float(norm(y) - 1),
                change=0.0,
                overlap=float(np.vdot(y, y).real),
                width=0,
                left=0,
                depth=0,
            )
            return (state[0], pair), m
        if not kick and p > 0:
            diff = goal - qy
            for _ in range(9 if self.adapt else 1):
                u, m = direction(x, diff, self.method, tol)
                it.append(m)
                if m["step"] < tol * 0.3 and len(it) > 1:
                    stop = "small"
                    break
                u *= min(1.0, 0.65 / max(1e-30, m["step"]))
                target = sym(x + u)
                target /= norm(target)
                if self.method == "lift":
                    z, aux = lift(x, target, n, e["j"], tol * 0.36, self.cap)
                    m.update(aux)
                else:
                    z = target
                new = goal - square(z)
                m.update(pre=float(norm(diff)), post=float(norm(new)), delta=float(norm(x - z)))
                if norm(new) > norm(diff) * 1.00001:
                    stop = "rejected"
                    break
                x = z
                diff = new
                m["accepted"] = True
                if m["step"] < tol * 0.6 or norm(new) < tol * 1e-4:
                    stop = "small"
                    break
                if m.get("fit", 0) > m["step"] * 0.9:
                    stop = "fit"
                    break
            else:
                stop = "limit"
        cores, m = schmidt(x, n, tol * (0.16 if kick else 0.12))
        z = unpack(cores, n)
        local = r + qy - square(z)
        residual = prior + local if self.feedback else local
        packed = pack_defect(residual)
        acc = [a for a in it if a.get("accepted")]
        worst = max(acc, key=lambda a: a.get("width", 0), default={})
        m.update(
            it=it,
            reason=stop,
            defect=float(norm(residual)),
            local=float(norm(local)),
            rounding=float(norm(unpack_defect(packed) - residual)),
            feedback_bytes=sum(t.nbytes for t in packed),
            tol=tol,
            compression=float(norm(z - x)),
            herm=float(norm(z - adj(z))),
            normal=float(norm(z) - 1),
            change=float(norm(z - y)),
            overlap=float(np.vdot(z, y).real),
            width=worst.get("width", 0),
            left=worst.get("left", 0),
            depth=len(acc) if self.method == "lift" else 0,
        )
        return (cores, packed), m

    def update(self, state, e, i):
        z, meta = self.proposal(state, e, i, 1.0)
        attempts = []
        retry = self.adapt and (
            (meta["reason"] == "rejected" and meta["defect"] > meta["tol"] * 0.15)
            or (len(meta["it"]) > 2 and meta["it"][0]["step"] > 0.2)
            or meta["reason"] == "limit"
            and meta["defect"] > meta["tol"] * 0.2
        )
        h = half(e) if retry else None
        if h is not None and h["q"] < e["q"]:
            b, m = self.proposal(state, h, i, 0.5)
            c, k = self.proposal(b, h, i, 0.5)
            dist = float(norm(unpack(z[0], self.n) - unpack(c[0], self.n)))
            if k["defect"] < 0.95 * meta["defect"]:
                attempts = [meta]
                z, meta = c, k
                meta["substep"] = m
            else:
                attempts = [m, k]
            meta["coarse_fine"] = dist
        meta["attempts"] = attempts
        return z, meta
