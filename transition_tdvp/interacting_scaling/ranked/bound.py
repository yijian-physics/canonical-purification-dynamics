from .witness import *
from .probe import product


def group(y, k):
    out = []
    for j in range(0, len(y), k):
        t = y[j]
        for a in y[j + 1 : j + k]:
            t = (t.reshape(-1, len(a)) @ a.reshape(len(a), -1)).reshape(len(t), -1, a.shape[-1])
        n = min(k, len(y) - j)
        matrix = (
            t.reshape(len(t), *([2, 2] * n), -1)
            .transpose([0, *range(1, 2 * n + 1, 2), *range(2, 2 * n + 1, 2), 2 * n + 1])
            .reshape(len(t), 2**n, 2**n, t.shape[-1])
        )
        out.append(matrix)
    return out


def gauge(y):
    b = [a.reshape(len(a), -1, a.shape[-1]) for a in y]
    u = [np.ones(1)]
    for a in b:
        s = (u[-1] @ a.reshape(len(a), -1)).reshape(a.shape[1], -1)
        x = np.linalg.eigh(s.conj().T @ s)[1][:, -1]
        u.append(x)
    u[-1] = np.ones(1)
    out = []
    for i in reversed(range(len(y))):
        a = b[i] @ u[i + 1]
        x = np.linalg.eigh(a @ a.conj().T)[1][:, -1].conj()
        if i:
            u[i] = x
        p = (u[i] @ a).reshape(y[i].shape[1:3])
        p = p * np.exp(-1j * np.angle(np.trace(p)))
        assert np.linalg.eigvalsh(p)[0] > 0
        out.append(np.linalg.inv((p + p.conj().T) * 0.5 * np.sqrt(len(p))))
    return out[::-1]


def bound(y, k):
    a = group(y, k)
    q = gauge(a)
    w = product(y)
    scale = 1.0
    b = []
    for i, (p, x) in enumerate(zip(q, a)):
        u = np.eye(1)
        for f in w[i * k : (i + 1) * k]:
            u = np.kron(u, np.linalg.inv(f))
        scale *= np.linalg.norm(p @ u, 2)
        b.append(np.einsum("ij,ajkb->aikb", p * np.sqrt(len(p)), x, optimize=True))
    prod = 1.0
    onsite = 1.0
    for p in q:
        prod *= np.linalg.norm(p, 2)
    for p in w:
        onsite *= np.linalg.norm(p, 2)
    # Add I to -B in a direct sum then gauge left to right.
    b[0] = -b[0]
    d = []
    for i, z in enumerate(b):
        m = z.reshape(len(z), -1, z.shape[-1])
        g = np.eye(z.shape[1]).reshape(1, -1, 1)
        if i == 0:
            e = np.concatenate([m, g], axis=2)
        elif i == len(b) - 1:
            e = np.concatenate([m, g], axis=0)
        else:
            e = np.zeros((len(m) + 1, m.shape[1], m.shape[-1] + 1), complex)
            e[:-1, :, :-1] = m
            e[-1, :, -1] = g.ravel()
        d.append(e)
    for i in range(len(d) - 1, 0, -1):
        a = d[i]
        q, r = np.linalg.qr(a.reshape(len(a), -1).T)
        d[i - 1] = d[i - 1] @ r.T
        d[i] = q.T.reshape(-1, a.shape[1], a.shape[-1])
    for i in range(len(d) - 1):
        a = d[i]
        u, s, v = np.linalg.svd(a.reshape(-1, a.shape[2]), full_matrices=False)
        d[i] = u.reshape(len(a), a.shape[1], -1)
        d[i + 1] = ((s[:, None] * v) @ d[i + 1].reshape(v.shape[1], -1)).reshape(
            len(s), d[i + 1].shape[1], -1
        )
    cols = np.eye(1)
    for i, z in enumerate(d):
        n = b[i].shape[1]
        o = z.transpose(0, 2, 1).reshape(len(z), z.shape[-1], n, n)
        cols = cols @ np.linalg.svd(o, compute_uv=False)[:, :, 0]
    return float(cols.item()), prod, scale, onsite


if __name__ == "__main__":
    for j in (0, 2, 5, 7, 9, 12, 14, 20, 25, 35):
        y = snap(17 + 35 * j)
        for k in (3, 4, 5):
            a = tick()
            print(j, k, *bound(y, k), tick() - a, flush=True)
