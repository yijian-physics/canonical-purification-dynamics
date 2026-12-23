"""Local marginal predictor on physical sites and one doubled-space polar update."""

import numpy as np
from scipy.linalg import eigh, qr, svd
from .spatial import apply_gate


def half(cores, indices, sites):
    """Open selected physical density legs. Reference legs are always traced."""
    e = np.ones((1, 1, 1))
    seen = []
    for t, j in zip(cores, indices):
        d = t.shape[-1]
        active = j in sites
        count = 4 if active else 1
        if e.shape[0] * count * d * d > 11000000:
            raise MemoryError("marginal environment")
        z = np.zeros((len(e), count, d, d), dtype=np.result_type(t, e))
        for h in range(2):
            for u in range(2):
                q = t[:, 2 * u + h, :].T @ e
                for v in range(2) if active else [u]:
                    z[:, 2 * u + v if active else 0] += q @ t[:, 2 * v + h, :].conj()
        e = z.reshape(-1, d, d)
        if active:
            seen.append(j)
    return e.reshape(len(e), -1), seen


def marginal(y, sites):
    """Split the double layer near the middle of the requested physical legs."""
    n = len(y)
    k = len(sites)
    if not 0 < k < n or len(set(sites)) != k:
        raise ValueError("context")

    def weight(j):
        l = sum(i < j for i in sites)
        return 4 ** max(l, k - l) * len(y[j]) ** 2

    j = min(range(1, n), key=weight)
    mid = max(t.shape[2] for t in y)
    if sites[0] + k <= n:
        ldim = len(y[sites[0]])
        rdim = y[sites[-1]].shape[-1]
        if ldim * rdim * 4**k <= 2400000:
            from .contract import panels

            return panels(y, sites)
    elif n <= 2 * k and mid >= 16:
        from .contract import panels

        return panels(y, sites)
    l, a = half(y[:j], range(j), sites)
    r, b = half([u.transpose(2, 1, 0) for u in y[j:][::-1]], range(n - 1, j - 1, -1), sites)
    paired = (l @ r.T).reshape((2,) * (2 * k))
    indices = [(a + b).index(i) * 2 for i in sites]
    return paired.transpose(*indices, *[i + 1 for i in indices]).reshape(2**k, -1)


def root(rho):
    v, q = eigh((rho + rho.conj().T) / 2, driver="evd", check_finite=False)
    if v[0] < -1.0e-9:
        raise ArithmeticError("invalid marginal")
    return (q * np.sqrt(np.maximum(v, 0))) @ q.conj().T


def train(a, b):
    """Fit in the joint column span. The exterior of the span is fixed."""
    q, r = qr(np.column_stack([a, b]), mode="economic", check_finite=False)
    x, y = np.hsplit(r, 2)
    u, _, v = svd(y @ x.conj().T + 1.0e-12 * np.eye(len(r)), check_finite=False)
    g = u @ v
    ident = np.eye(len(g))
    check = max(np.linalg.norm(g.conj().T @ g - ident), np.linalg.norm(q.conj().T @ q - ident))
    turn = g - ident

    def act(z):
        return z + q @ (turn @ (q.conj().T @ z))

    act.factors = (q, turn)
    return act, dict(unitarity=float(check), fit=float(np.linalg.norm(act(a) - b)), rank=len(q.T))


def predict(y, sites, F, p, w, before):
    n = len(y)
    if len(sites) + before > w or before < 0 or w + 2 >= n:
        raise ValueError("proper window")
    context = tuple((sites[0] - before - 1 + i) % n for i in range(w + 2))
    assert context[1 + before : 1 + before + len(sites)] == sites
    rho = marginal(y, context)
    u = np.kron(np.kron(np.eye(2 ** (before + 1)), F), np.eye(2 ** (w + 1 - before - len(sites))))
    out = (1 - p) * rho + p * u @ rho @ u.conj().T

    def unfold(x):
        k = w + 2
        return (
            x.reshape((2,) * (2 * k))
            .transpose(*[i for j in range(1, k - 1) for i in (j, k + j)], 0, k, k - 1, 2 * k - 1)
            .reshape(4**w, -1)
        )

    a, b = map(lambda x: unfold(root(x)), (rho, out))
    act, info = train(a, b)
    window = context[1:-1]
    return window, act, dict(**info, width=w, query=w + 2, left=window[0], context=context[0])


def update(y, sites, F, p, w, before, tol, record=None):
    window, act, info = predict(y, sites, F, p, w, before)
    if record is not None:
        record.extend(act.factors)
    z, cost = apply_gate(y, window, act, tol)
    return z, dict(**info, **cost, status="complete", iterations=1, matvecs=0)
