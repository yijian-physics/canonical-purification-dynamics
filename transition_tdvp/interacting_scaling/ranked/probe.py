from .witness import *


def product(y):
    m = [np.eye(1)]
    for q in y:
        m.append(np.einsum("ab,asi,bsj->ij", m[-1], q, q.conj(), optimize=True))
    r = np.eye(1)
    out = []
    for l, q in reversed(list(zip(m, y))):
        p = np.einsum("ab,asi,bsj,ij->s", l, q, q.conj(), r, optimize=True)
        v = np.einsum("ab,asi,btj,ij->st", l, q, q.conj(), r, optimize=True)
        a = np.linalg.eigh(v)[1][:, -1].reshape(2, 2)
        a = a * np.exp(-1j * np.angle(np.trace(a)))
        out.append(np.linalg.inv(np.sqrt(2) * a))
        r = np.einsum("asi,bsj,ij->ab", q, q.conj(), r, optimize=True)
    return out[::-1]


def check(y):
    w = product(y)
    z = [np.sqrt(2) * np.kron(a, np.eye(2)) @ b for a, b in zip(w, y)]
    b = [b.copy() for b in z]
    b[0] = -b[0]
    g = [np.eye(2).reshape(1, 4, 1)] * len(z)
    d = add(g, b)
    for i in range(len(d) - 1, 0, -1):
        a = d[i]
        q, r = np.linalg.qr(a.reshape(len(a), -1).T)
        d[i - 1] = d[i - 1] @ r.T
        d[i] = q.T.reshape(-1, 4, a.shape[-1])
    for i in range(len(d) - 1):
        a = d[i]
        u, s, v = np.linalg.svd(a.reshape(-1, a.shape[2]), full_matrices=False)
        d[i] = u.reshape(len(a), 4, -1)
        d[i + 1] = ((s[:, None] * v) @ d[i + 1].reshape(v.shape[1], -1)).reshape(len(s), 4, -1)

    def upper(k):
        cols = np.eye(1)
        for j in range(0, len(y), k):
            t = d[j]
            for a in d[j + 1 : j + k]:
                t = (t.reshape(-1, len(a)) @ a.reshape(len(a), -1)).reshape(len(t), -1, a.shape[-1])
            n = min(k, len(y) - j)
            matrix = (
                t.reshape(len(t), *([2, 2] * n), -1)
                .transpose([0, 2 * n + 1, *range(1, 2 * n + 1, 2), *range(2, 2 * n + 1, 2)])
                .reshape(len(t), t.shape[-1], 2**n, 2**n)
            )
            cols = cols @ np.linalg.svd(matrix, compute_uv=False)[:, :, 0]
        return float(cols.item())

    return (
        np.prod([np.linalg.norm(a, 2) for a in w]),
        np.linalg.norm(d[-1]) / 2 ** (len(y) / 2),
        upper(1),
        upper(3),
        upper(5),
    )


if __name__ == "__main__":
    for j in (0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 25, 30, 35, 40, 50, 60, 72):
        print(j, *check(snap(17 + 35 * j)), flush=True)
