"""Optional alternating endpoint correction using a fixed exact MPO source."""

from block import *
from scores import score, small


def rho(u, p):
    z = np.einsum("aib,cjd->acijbd", u, u).reshape(len(u) ** 2, 4, -1)
    return pauli((1 - p) * z + p * z[:, ::-1])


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
    labs = [np.array([0])] * (n + 1)
    for j in range(n - 1):
        u, r = np.linalg.qr(a[j].reshape(-1, a[j].shape[2]))
        a[j] = u.reshape(len(a[j]), 4, -1)
        a[j + 1] = np.tensordot(r, a[j + 1], axes=1)
    for j in reversed(range(1, n)):
        q = (Q[:, None] ^ labs[j + 1]).ravel()
        g, u, labs[j], _ = reduce_right(a[j].reshape(-1, len(q)), q, len(a[j]), 1.0e-13)
        a[j] = u.reshape(-1, 4, len(labs[j + 1]))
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
        tags = (labs[i][:, None] ^ Q).ravel()
        g, s, labs[i + 1], tail = reduce_right(z.reshape(len(tags), -1).T, tags, pa.cap, 1.0e-10)
        a[i] = s.T.reshape(len(labs[i]), 4, -1)
        a[i + 1] = g.T.reshape(-1, 4, len(labs[i + 2]))
        a[i + 1] /= norm(a[i + 1])
        E = propagate(E, a[i], False)
        F = overlap(F, a[i], u)
        report.append((log, tail))
        u = v
    return report


def post(source, label, cap, sweeps=2, steps=1, iters=12, shift=0.01, relax=1.0, D=12, p=0.25):
    t = time.perf_counter()
    y = load(source)
    n = len(y)
    a, labs = rediscover(y)
    psi = inputs(n, D)
    pa = Params(cap=cap, steps=steps, iters=iters, shift=shift, stop=1.0e-7)
    for k in range(sweeps):
        old = time.perf_counter()
        log = sweep(a, labs, psi, pa, p, relax)
        sec = time.perf_counter() - old
        dest = label + str(k + 1)
        z = [physical(x) for x in a]
        if k % 2:
            z = [x.transpose(2, 1, 0) for x in z[::-1]]
        save(z, dest)
        w = score(dest, False, p)
        w.update(sec=sec, post=[source, label, cap, sweeps, steps, iters, shift, relax, D, p])
        json.dump(w, open(dest + ".audit", "w"))
        json.dump(log, open(dest + ".log", "w"))
        print(small(w), flush=True)
        psi = [u.transpose(2, 1, 0) for u in psi[::-1]]
        a = [u.transpose(2, 1, 0) for u in a[::-1]]
        labs = labs[::-1]


if __name__ == "__main__":
    post(sys.argv[1], sys.argv[2], int(sys.argv[3]), **json.loads(sys.argv[4]))
