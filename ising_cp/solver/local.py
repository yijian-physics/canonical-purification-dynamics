"""Fixed-rank one-site endpoint sweeps. No rank reduction inside a sweep."""

from simulate import *


def pass1(a, labs, psi, pa, p, relax):
    n = len(a)

    def absorb(k, pair):
        R, G = pair
        t = a[k].transpose(2, 1, 0)
        return propagate(R, t, False), overlap(G, t, rho(psi[k].transpose(2, 1, 0), p))

    right = Suffix(n, 1, (eye_env(), np.ones((1, 1))), absorb)
    E = eye_env()
    F = np.ones((1, 1))
    logs = []
    for i in range(n):
        u = rho(psi[i], p)
        R, G = right[i + 1]
        goal = matrix(np.einsum("la,aib,rb->lir", F, u, G, optimize=True))
        z, log = step(a[i], labs, i, i, E, R, pa, 0, goal=goal, relax=relax)
        if i == n - 1:
            a[i] = z
            break
        tags = join(labs[i], site)
        g, s, labs[i + 1], tail = reduce_right(
            z.reshape(len(tags[0]), -1).T, tags, len(labs[i + 1][0]), 1.0e-13
        )
        a[i] = s.T.reshape(len(labs[i][0]), 4, -1)
        a[i + 1] = np.tensordot(g.T, a[i + 1], axes=1)
        a[i + 1] /= norm(a[i + 1])
        E = propagate(E, a[i], False)
        F = overlap(F, a[i], u)
        logs.append((log, tail))
    return logs


def go(
    src, name, cap, sweeps=4, p=0.25, shift=0.015, relax=0.8, iters=12, reflect=True, stepcount=1
):
    print(mode, "radial", os.getenv("RADIAL", "0"), locals().copy(), flush=True)
    y = load(src)
    n = len(y)
    D = {8: 20, 10: 20, 12: 20, 16: 14, 32: 16, 64: 18, 128: 22, 256: 26}[n]
    if reflect:
        y = trim(symproj(y)[0], cap)
    a, labs = rediscover(y)
    psi = inputs(n, D)
    pa = Params(cap=cap, steps=stepcount, iters=iters, shift=shift, stop=1.0e-8)
    print(0, json.dumps(stats(y, p)), flush=True)
    for k in range(sweeps):
        t = time.perf_counter()
        logs = pass1(a, labs, psi, pa, p, relax)
        z = mirror(a) if k % 2 else list(a)
        label = name + "_" + str(k + 1)
        save(z, label)
        json.dump(logs, open("logs/" + label + ".log", "w"))
        print(
            k + 1,
            round(time.perf_counter() - t, 3),
            dist(y, z),
            json.dumps(stats(z, p)),
            flush=True,
        )
        psi = mirror(psi)
        a = mirror(a)
        labs = labs[::-1]
        y = z


if __name__ == "__main__":
    go(
        sys.argv[1],
        sys.argv[2],
        int(sys.argv[3]),
        **json.loads(sys.argv[4] if len(sys.argv) > 4 else "{}")
    )
