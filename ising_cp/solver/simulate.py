from refine import *
from mirror import project as symproj, mirror, trim
from physics import dist, entropy
from observe import environments, linear, covariance
import contextlib


def stats(y, p):
    n = len(y)
    pairs = [(i, i + 1) for i in range(n - 1)] + [(n // 4, n - 1 - n // 4), (0, n - 1)]
    norm, z, xx, rr = linear(y, environments(y), pairs)
    g = covariance(n)
    z0 = np.diag(g)
    x0 = np.array([np.linalg.det(-g[a + 1 : b + 1, a:b]) for a, b in pairs])
    if mode == "Z":
        x0 *= (1 - 2 * p) ** 2
    else:
        z0 = z0 * (1 - 2 * p)
    return dict(
        S=entropy(y),
        odd=0.5 * dist(y, mirror(y)),
        norm=norm,
        Z=max(abs(z - z0)),
        XX=max(abs(xx[:-2] - x0[:-2])),
        far=xx[-2] - x0[-2],
        edge=xx[-1] - x0[-1],
        R=max(abs(rr)),
    )


def simulate(
    n,
    cap,
    name,
    p=0.25,
    sweeps=2,
    shift=0.01,
    relax=1.0,
    iters=12,
    steps=1,
    source="",
    reflect=False,
    forward=0.006,
    D=None,
    fiters=10,
    fsteps=3,
):
    D = D or {8: 20, 10: 20, 12: 20, 16: 14, 32: 16, 64: 18, 128: 22, 256: 26}[n]
    print(json.dumps(dict(axis=mode, config=locals().copy())), flush=True)
    t = time.perf_counter()
    if source:
        y = load(source)
    else:
        with open("logs/" + name + ".jsonl", "w") as f, contextlib.redirect_stdout(f):
            y = run(n, cap, name, p=p, D=D, steps=fsteps, iters=fiters, shift=forward)
    print(0, round(time.perf_counter() - t, 3), json.dumps(stats(y, p)), flush=True)
    if reflect:
        y = trim(symproj(y)[0], cap)
    a, labs = rediscover(y)
    psi = inputs(n, D)
    pa = Params(cap=cap, steps=steps, iters=iters, shift=shift, stop=1.0e-7)
    for k in range(sweeps):
        old = time.perf_counter()
        logs = sweep(a, labs, psi, pa, p, relax)
        sec = time.perf_counter() - old
        label = name + "_" + str(k + 1)
        z = [physical(x) for x in a]
        if k % 2:
            z = mirror(z)
        save(z, label)
        json.dump(logs, open("logs/" + label + ".log", "w"))
        print(k + 1, round(sec, 3), round(dist(y, z), 7), json.dumps(stats(z, p)), flush=True)
        psi = mirror(psi)
        a = mirror(a)
        labs = labs[::-1]
        if reflect and k % 2 and k + 1 < sweeps:
            z = trim(symproj(z)[0], cap)
            a, labs = rediscover(z)
        y = z


if __name__ == "__main__":
    simulate(
        int(sys.argv[1]),
        int(sys.argv[2]),
        sys.argv[3],
        **json.loads(sys.argv[4] if len(sys.argv) > 4 else "{}")
    )
