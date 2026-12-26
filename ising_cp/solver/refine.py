"""Optional alternating endpoint correction using a fixed exact MPO source."""

from block import *


def rho(u, p):
    z = np.einsum("aib,cjd->acijbd", u, u).reshape(len(u) ** 2, 4, -1)
    if mode == "X":
        return (1 - p) * z + p * z[:, ::-1]
    return z * np.array([1, 1 - 2 * p, 1 - 2 * p, 1])[None, :, None]


def overlap(e, t, b):
    # Tr(t^T b)
    return sum(t[:, j].T @ e @ b[:, j] for j in range(4))


def project(u, v, f, g):
    s = (f @ u.reshape(len(u), -1)).reshape(4 * len(f), -1)
    t = (v.reshape(-1, v.shape[2]) @ g.T).reshape(len(v), -1)
    return matrix(ptrans((s @ t).reshape(len(f), 4, 4, len(g)), True))


def rediscover(y):
    # canonicalize to left, then right with transpose and parity symmetry
    n = len(y)
    a = [pauli(t.real) for t in y]
    labs = [edge()] * (n + 1)
    for j in range(n - 1):
        u, r = np.linalg.qr(a[j].reshape(-1, a[j].shape[2]))
        a[j] = u.reshape(len(a[j]), 4, -1)
        a[j + 1] = np.tensordot(r, a[j + 1], axes=1)
    for j in reversed(range(1, n)):
        q = join(site, labs[j + 1])
        g, u, labs[j], _ = reduce_right(a[j].reshape(-1, len(q[0])), q, len(a[j]), 1.0e-13)
        a[j] = u.reshape(-1, 4, len(labs[j + 1][0]))
        a[j - 1] = a[j - 1] @ g
    a[0] /= norm(a[0])
    return a, labs


def sweep(a, labs, psi, pa, p, relax):
    n = len(a)

    def absorb(k, pair):
        R, G = pair
        t = a[k].transpose(2, 1, 0)
        return propagate(R, t, False), overlap(G, t, rho(psi[k].transpose(2, 1, 0), p))

    right = Suffix(n, 2, (eye_env(), np.ones((1, 1))), absorb)
    E = eye_env()
    F = np.ones((1, 1))
    report = []
    u = rho(psi[0], p)
    for i in range(n - 1):
        v = rho(psi[i + 1], p)
        R, G = right[i + 2]
        goal = project(u, v, F, G)
        old = np.tensordot(a[i], a[i + 1], axes=1)
        z, log = step(old, labs, i, i, E, R, pa, 0, goal=goal, relax=relax)
        tags = join(labs[i], site)
        g, s, labs[i + 1], tail = reduce_right(
            z.reshape(len(tags[0]), -1).T, tags, pa.cap, 1.0e-10
        )
        a[i] = s.T.reshape(len(labs[i][0]), 4, -1)
        a[i + 1] = g.T.reshape(-1, 4, len(labs[i + 2][0]))
        a[i + 1] /= norm(a[i + 1])
        E = propagate(E, a[i], False)
        F = overlap(F, a[i], u)
        report.append((log, tail))
        u = v
    return report
