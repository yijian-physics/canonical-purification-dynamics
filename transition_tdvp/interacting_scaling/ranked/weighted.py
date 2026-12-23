from .bound import *


def vector(y):
    outs = [t.reshape(len(t), -1, t.shape[-1]) for t in y]
    for i in range(len(outs) - 1, 0, -1):
        a = outs[i]
        q, r = np.linalg.qr(a.reshape(len(a), -1).T)
        outs[i - 1] = outs[i - 1] @ r.T
        outs[i] = q.T.reshape(-1, a.shape[1], a.shape[-1])
    for i in range(len(outs) - 1):
        a = outs[i]
        u, s, v = np.linalg.svd(a.reshape(-1, a.shape[-1]), full_matrices=False)
        outs[i] = u.reshape(len(a), a.shape[1], -1)
        outs[i + 1] = ((s[:, None] * v) @ outs[i + 1].reshape(v.shape[1], -1)).reshape(
            len(s), outs[i + 1].shape[1], -1
        )
    return [t.reshape(len(t), x.shape[1], x.shape[2], -1) for t, x in zip(outs, y)]


def estimate(y, k):
    b = vector(group(y, k))
    w = product(y)
    prod = scale = 1.0
    cols = np.array([1.0])
    c = 1.0
    for i, z in enumerate(b):
        p = z[0, :, :, 0]
        phase = np.trace(p)
        phase /= abs(phase)
        c *= phase
        p = p * phase.conj()
        n = len(p)
        assert np.linalg.norm(p - p.conj().T) < 1e-9 and np.linalg.eigvalsh(p)[0] > 0
        inv = np.linalg.inv((p + p.conj().T) * 0.5)
        q = inv / np.sqrt(n)
        u = np.eye(1)
        for f in w[i * k : (i + 1) * k]:
            u = np.kron(u, np.linalg.inv(f))
        scale *= np.linalg.norm(q @ u, 2)
        prod *= np.linalg.norm(q, 2)
        wrapped = inv @ z.transpose(0, 3, 1, 2)
        cols = cols @ np.linalg.svd(wrapped, compute_uv=False)[:, :, 0]
    return cols[0] - 1 + abs(c - 1), prod, scale


if __name__ == "__main__":
    for j in (0, 2, 4, 6, 8, 10, 12, 15, 19, 25):
        y = snap(17 + 35 * j)
        for k in (4, 5, 6):
            a = tick()
            print(j, k, *estimate(y, k), tick() - a, flush=True)
