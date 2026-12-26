from simulate import *
from seed import seed
from ope import step as opstep, A, P, Z, I
from entropy import entropy
from observe import covariance
from functools import lru_cache
from mirror import project as ref

Dgs = {8: 20, 10: 20, 12: 20, 16: 14, 32: 16, 64: 18, 128: 22, 256: 26}


@lru_cache(None)
def refs(n, p):
    r = n // 8
    g = covariance(n)
    i = (n - r) // 2
    j = i + r
    return i, j, g, np.linalg.det(-g[i + 1 : j + 1, i:j]), np.linalg.det(g[i:j, i:j])


def check(y, p):
    n = len(y)
    i, j, g, C, M = refs(n, p)
    z = np.kron(Z, I)
    v = [np.ascontiguousarray(a.transpose(1, 0, 2)) for a in y]
    l = [np.ones((1, 1))]
    r = [np.ones((1, 1))]
    for a in v:
        l.append(opstep(a, l[-1]))
    for a in v[::-1]:
        r.append(opstep(a.transpose(0, 2, 1), r[-1]))
    r = r[::-1]

    def two(i, j, op):
        t = opstep(v[i], l[i], op)
        for k in range(i + 1, j):
            t = opstep(v[k], t)
        return np.vdot(opstep(v[j], t, op), r[j + 1])

    tmp = l[i]
    for k in range(i, j):
        tmp = opstep(v[k], tmp, z)
    return np.array(
        [
            two(i, j, P) / C,
            two(i, j, A) / C / (1 - 2 * p) ** 2,
            np.vdot(tmp, r[j]) / M,
            max(abs(np.vdot(opstep(u, l[b], z), r[b + 1]) - g[b, b]) for b, u in enumerate(v)),
            two(i, i + 1, A) / (-g[i + 1, i]) / (1 - 2 * p) ** 2,
            entropy(y),
        ]
    )


def fmt(q):
    return " ".join(f"{x:.7f}" for x in q)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(name, fmt(check(ref(load(name))[0], float(name[1:3]) / 100)))
