"""Physical one-site Galerkin frames with numerical adjoint-invariance checks."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from ..projected import _COORDS as C
from ..projected import _PAULI as P

SITE = np.einsum("aij,bjk,cki->abc", P, P, P)
UNIT = np.ones((1, 1, 1), complex)


def physical(y):
    return [np.einsum("apb,ps->asb", a, C) for a in y]


def norm(y):
    e = np.ones((1, 1))
    for a in y:
        e = a.reshape(-1, a.shape[2]).T @ (e @ a.reshape(a.shape[0], -1)).reshape(-1, a.shape[2])
    return float(np.sqrt(e.item()))


def gate(y, i, w, op, cap, tol):
    a = y[i]
    for b in y[i + 1 : i + w]:
        a = (a.reshape(-1, a.shape[-1]) @ b.reshape(len(b), -1)).reshape(len(a), -1, b.shape[-1])
    a = op @ a
    for j in range(i, i + w - 1):
        d = len(a)
        u, s, v = np.linalg.svd(a.reshape(d * 4, -1), full_matrices=False)
        k = min(cap, max(1, np.count_nonzero(s > s[0] * tol)))
        y[j] = u[:, :k].reshape(d, 4, k)
        a = (s[:k, None] * v[:k]).reshape(k, -1, a.shape[2])
    y[i + w - 1] = a


def kron(args):
    t = np.ones((1, 1))
    for a in args:
        t = np.kron(t, a)
    return t


def rotate(y, h, H, cap, tol):
    for c, op in H:
        i = min(op)
        terms = [op.get(k, np.eye(2)) for k in range(i, max(op) + 1)]
        left = [C.conj() @ np.kron(a, np.eye(2)) @ C.T for a in terms]
        A = kron(left)
        gate(y, i, len(terms), expm(h * c * 2 * A.imag), cap, tol)


def opening(vectors, H, L, h, cap=12, tol=1.0e-7):
    """Positive short step from product vectors. Rounding errors are numerical."""
    if h <= 0 or cap < 1 or not 0 <= tol < 1 or len(vectors) == 0:
        raise ValueError("invalid opening")
    if any(g < 0 for g, _ in L):
        raise ValueError("negative jump rate")
    if any(max(op) - min(op) >= 4 for _, op in [*H, *L]):
        raise ValueError("opening gates limited to four contiguous physical sites")
    y = [(C.conj() @ np.outer(v, np.conj(v)).ravel()).real.reshape(1, 4, 1) for v in vectors]
    rotate(y, h / 2, H, cap, tol)
    for g, op in L:
        i = min(op)
        terms = [op.get(k, np.eye(2)) for k in range(i, max(op) + 1)]
        rot = kron([C.conj() @ np.kron(a, a.conj()) @ C.T for a in terms]).real
        gate(y, i, len(terms), np.eye(len(rot)) + np.sqrt(h * g) * rot, cap, tol)
    rotate(y, h / 2, H[::-1], cap, tol)
    y = compress(y, cap, tol)
    y[0] /= norm(y)
    return y


def compress(y, cap, tol):
    cores, _, scale = canonical(y)
    a = cores[-1] * scale
    for j in range(len(y) - 1, 0, -1):
        u, s, v = np.linalg.svd(a.reshape(len(a), -1), full_matrices=False)
        k = min(cap, max(1, np.count_nonzero(s > tol * s[0])))
        cores[j] = v[:k].reshape(k, 4, -1)
        a = cores[j - 1] @ (u[:, :k] * s[:k])
    cores[0] = a
    return cores


def canonical(y):
    Q = []
    G = [np.ones((1, 1))]
    for a in y:
        g = G[-1]
        m = (g @ a.reshape(len(a), -1)).reshape(len(g) * 4, -1)
        q, r = np.linalg.qr(m)
        Q.append(q.reshape(len(g), 4, -1))
        G.append(r)
    return Q, G, G[-1].item()


def flip(y):
    return [a.transpose(2, 1, 0) for a in y[::-1]]


def exterior(q, ops):
    """Project a product map on a canonical prefix."""
    if not ops:
        return np.eye(q[-1].shape[-1] if q else 1)
    lo = min(ops)
    env = np.eye(len(q[lo]))
    for i in range(lo, len(q)):
        a = q[i]
        u = ops.get(i)
        b = a if u is None else u @ a
        b = env @ b.reshape(len(b), -1)
        k = a.shape[-1]
        env = a.reshape(-1, k).T @ b.reshape(-1, k)
    return env


def advance(e, a, op=None):
    """Three copies of the exterior basis. Apply op to the product before testing."""
    m = a.reshape(-1, a.shape[-1])
    test = m if op is None else (op.T @ a).reshape(m.shape)
    tile = np.einsum("abc,pqr->apbqcr", e, SITE).reshape(len(m), len(m), len(m))
    b = tile @ m
    b = b.transpose(0, 2, 1) @ m
    b = b.transpose(1, 2, 0) @ test
    return b.transpose(2, 1, 0)


def triples(q):
    es = [UNIT]
    for a in q:
        es.append(advance(es[-1], a))
    return es


def changed(q, env, ops):
    if not ops:
        return env[-1]
    start = min(ops)
    e = env[start]
    for j in range(start, len(q)):
        e = advance(e, q[j], ops.get(j))
    return e


def left(a):
    return C.conj() @ np.kron(a, np.eye(2)) @ C.T


def term_maps(H, L):
    """Real part of each product on Hermitian inputs. No lattice labels."""
    for c, op in H:
        yield -2j * c, {i: left(a) for i, a in op.items()}, 0.0
    for g, op in L:
        jump = {i: (C.conj() @ np.kron(a, a.conj()) @ C.T).real for i, a in op.items()}
        rate = {i: a.conj().T @ a for i, a in op.items()}
        if all(np.linalg.norm(a - np.eye(2)) < 1e-13 for a in rate.values()):
            yield g, jump, -g
        else:
            yield g, jump, 0.0
            yield -g, {i: left(a) for i, a in rate.items()}, 0.0


def projection(q, ops):
    m = exterior(q, ops)
    if not ops:
        return m, 1.0
    # Fraction of the adjoint action captured on the orthonormal prefix.
    adjoint = {i: a @ a.conj().T for i, a in ops.items()}
    if all(np.linalg.norm(a - np.eye(4)) < 1.0e-13 for a in adjoint.values()):
        size = len(m)
    else:
        size = np.trace(exterior(q, adjoint)).real
    return m, np.vdot(m, m).real / size if size > 1.0e-28 else 0.0


@dataclass
class Action:
    mat: np.ndarray
    extra: list


def assign(q, r, H, L):
    """Choose a center independently for each physical product map.

    A projected product matrix can act directly on the projected square if
    the test space is adjoint invariant. Otherwise keep the original factors
    and contract the modified triple environments for the exact source.
    """
    n = len(q)
    groups = {}
    worst = 0.0
    for weight, op, shift in term_maps(H, L):
        best = None
        if not op or min(op) < 0 or max(op) >= n:
            raise ValueError("operator outside chain or empty support")
        # Roundoff ties must not move the active site between RK stages.
        # Visit the midpoint first, then break equal distances to the left.
        span = range(min(op), max(op) + 1)
        for i in sorted(span, key=lambda j: abs(2 * j - min(op) - max(op))):
            lo = {k: v for k, v in op.items() if k < i}
            hi = {n - 1 - k: v for k, v in op.items() if k > i}
            a, fa = projection(q[:i], lo)
            c, fc = projection(r[: n - 1 - i], hi)
            loss = abs(1.0 - fa * fc)
            if best is None or loss < best[0] - 1.0e-13:
                best = (loss, i, a, op.get(i, np.eye(4)), c, lo, hi)
        loss, i, a, b, c, lo, hi = best
        worst = max(worst, np.sqrt(loss))
        dim = len(a) * 4 * len(c)
        if i not in groups:
            groups[i] = Action(np.zeros((dim, dim)), [])
        g = groups[i]
        if loss < 1.0e-13:
            g.mat += (weight * kron([a, b, c])).real
        else:
            g.extra.append((weight, lo, b, hi))
        if shift:
            g.mat.flat[:: dim + 1] += shift
    return groups, worst


def correction(g, q, r, l, s, i):
    j = len(q) - 1 - i
    for weight, lo, b, hi in g.extra:
        a = changed(q[:i], l[: i + 1], lo)
        c = changed(r[:j], s[: j + 1], hi)
        p = (b @ SITE.reshape(4, -1)).reshape(SITE.shape)
        yield a, weight * p, c


def metric(l, r, x, p=SITE):
    m = np.einsum("acd,pqr,bef,cqe->apbdrf", l, p, r, x, optimize=True)
    return m.real.reshape(x.size, x.size)


def velocity(m, x, b, cut=1e-9):
    """Solve on the positive range of the local projected anticommutator."""
    v = x.ravel()
    w, q = np.linalg.eigh((m + m.T) / 2)
    if w[-1] <= 0:
        raise ArithmeticError("empty positive projected range")
    use = w > cut * w[-1]
    u = q[:, use]
    dz = u @ ((u.T @ b) / (2 * w[use]))
    dz -= v * (dz @ v) / (v @ v)
    res = np.linalg.norm(2 * m @ dz - b) / max(1e-16, np.linalg.norm(b))
    return dz.reshape(x.shape), res


def to_center(a, g, f):
    return (g @ a.reshape(len(a), -1)).reshape(a.shape) @ f.T


def from_center(x, g, f):
    return np.linalg.solve(g, x.reshape(len(g), -1)).reshape(x.shape) @ np.linalg.inv(f).T


def field(y, H, L, stats):
    """Evaluate the full simultaneous core ODE, never a split time step."""
    n = len(y)
    q, G, _ = canonical(y)
    r, F, _ = canonical(flip(y))
    d, w = assign(q, r, H, L)
    l = triples(q)
    s = triples(r)
    vs = {}
    worst = 0.0
    for i, g in d.items():
        j = n - 1 - i
        x = to_center(y[i], G[i], F[j])
        m = metric(l[i], s[j], x)
        b = g.mat @ (m @ x.ravel())
        for a, p, c in correction(g, q, r, l, s, i):
            b += metric(a, c, x, p) @ x.ravel()
        v, res = velocity(m, x, b)
        worst = max(worst, res)
        vs[i] = from_center(v, G[i], F[j])
    stats.append((w, worst, len(vs)))
    return vs


def step(y, h, H, L, stats):
    def add(y, k, b):
        z = y.copy()
        for i in k:
            z[i] = y[i] + b * k[i]
        return z

    def f(y):
        return field(y, H, L, stats)

    a = f(y)
    b = f(add(y, a, h / 2))
    c = f(add(y, b, h / 2))
    d = f(add(y, c, h))
    for k, t in [(a, h / 6), (b, h / 3), (c, h / 3), (d, h / 6)]:
        y = add(y, k, t)
    y[0] = y[0] / norm(y)
    return y


def channel(y, op, end, *, ceiling=0.22, scale=0.12, cut=1e-9):
    """One unitary string jump at unit rate. Cache the fixed exterior."""
    if not np.isfinite(end) or end <= 0 or ceiling <= 0 or scale <= 0:
        raise ValueError("positive finite exposure and step controls required")
    if any(np.linalg.norm(a.conj().T @ a - np.eye(2)) > 1e-12 for a in op.values()):
        raise ValueError("supply a product of unitary factors")
    n = len(y)
    q, G, _ = canonical(y)
    r, F, _ = canonical(flip(y))
    actions, leak = assign(q, r, [], [(1.0, op)])
    ((i, g),) = actions.items()
    j = n - 1 - i
    l = triples(q[:i])
    s = triples(r[:j])
    x = to_center(y[i], G[i], F[j])
    extra = list(correction(g, q, r, l, s, i))
    # Cache small trilinear forms only. Avoid a D^3 allocation at larger bond.
    tensor = None
    if x.size <= 96:
        tensor = np.einsum("acd,pqr,bef->apbdrfcqe", l[-1], SITE, s[-1])
        tensor = tensor.real.reshape(x.size**2, x.size).copy()
    u = 0.0
    traj = []
    errors = []

    def f(x):
        if tensor is not None:
            m = (tensor @ x.ravel()).reshape(x.size, x.size)
        else:
            m = metric(l[-1], s[-1], x)
        b = g.mat @ (m @ x.ravel())
        for a, p, c in extra:
            b += metric(a, c, x, p) @ x.ravel()
        v, res = velocity(m, x, b, cut)
        errors.append(res)
        return v

    while u < end:
        a = f(x)
        h = min(ceiling, scale / max(np.vdot(a, a).real, 1.0e-25), end - u)
        b = f(x + 0.5 * h * a)
        c = f(x + 0.5 * h * b)
        d = f(x + h * c)
        x = x + (h / 6) * (a + 2 * b + 2 * c + d)
        x = x / np.linalg.norm(x)
        u = end if u + h >= end - 1.0e-14 else u + h
        traj.append((u, from_center(x, G[i], F[j])))
        if len(traj) > 1000:
            raise ArithmeticError("exposure budget")
    return i, traj, leak, max(errors)


def conjugate(y, op):
    out = y.copy()
    for i, a in op.items():
        out[i] = (C.conj() @ np.kron(a, a.conj()) @ C.T).real @ y[i]
    return out
