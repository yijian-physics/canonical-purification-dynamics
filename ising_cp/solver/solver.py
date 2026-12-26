"""Product-weighted Petrov--Galerkin sweeps. For real Z-dephasing in even parity."""

from probes import *
from labels import *
from block import matrix, back, pack_left, pack_right, eye_env, inputs
from scipy.sparse.linalg import gmres, LinearOperator
import fast
from pathlib import Path


def prop(e, t, scale):
    t = t.reshape(len(t), 2, 2, -1)
    l, _, _, r = t.shape
    a = (e.reshape(-1, l) @ t.reshape(l, -1)).reshape(l, l, 2, 2, r)
    a = a.transpose(0, 3, 4, 1, 2).reshape(-1, 2 * l) @ t.swapaxes(1, 2).reshape(2 * l, -1)
    a = a.reshape(l, 2, r, 2, r).transpose(0, 3, 1, 4, 2).reshape(4 * l, -1)
    return ((t.reshape(-1, 4, r) * scale[None, :, None]).reshape(4 * l, r).T @ a).reshape(r, r, r)


def push(g, a, s):
    # g[L,x',x] pushed through uncontracted physical source
    h = a.shape[2]
    x = (g.reshape(-1, len(a)) @ a.reshape(len(a), -1)).reshape(len(g), len(a), 2 * h)
    y = (a.reshape(len(a), -1).T @ x.transpose(1, 0, 2).reshape(len(a), -1)).reshape(
        2, h, len(g), 2, h
    )
    return y.transpose(2, 0, 3, 1, 4).reshape(len(g), 4, h * h) * s[None, :, None]


def over(g, b, a, s):
    return (b.reshape(-1, b.shape[-1]).T @ push(g, a, s).reshape(-1, a.shape[2] ** 2)).reshape(
        -1, a.shape[2], a.shape[2]
    )


def source(g, r, a, b, s):
    v = push(g, a, s)
    if b is not None:
        t = push(r, b.transpose(2, 1, 0), s)
        return matrix(
            (v.reshape(4 * len(g), -1) @ t.reshape(4 * len(r), -1).T)
            .reshape(len(g), 4, len(r), 4)
            .transpose(0, 1, 3, 2)
        )
    return matrix(
        (v.reshape(4 * len(g), -1) @ r.reshape(len(r), -1).T).reshape(len(g), 4, len(r))
    )


def update(old, E, R, lt, rt, target, w, shift, relax, iters, radius, radial):
    z = matrix(old)
    z /= norm(z)
    pl, lx, lv = lt
    pr, rx, rv = rt
    d = z.shape[1]
    mask = lv[:, None, None, None] * rv[None, None, None, :]

    def tr(b):
        return b[lx][:, :, :, rx].swapaxes(1, 2) * mask

    def sym(b):
        return (b + tr(b)) * 0.5

    z = sym(z)
    target = sym(target)
    idx = np.array([j.bit_count() for j in range(d)])
    h = w ** (0.5 * idx)
    weights = h[None, :, None, None] * h[None, None, :, None]
    qp = idx & 1
    valid = np.flatnonzero(
        (
            (pl[:, None, None, None] ^ (2 * qp)[None, :, None, None] ^ qp[None, None, :, None])
            == pr[None, None, None, :]
        ).ravel()
    )
    left = fast.build(pack_left(E, z), fast.plan(pl, pr, d, R), d)
    c = sym(left(z) * weights)
    unit = np.vdot(z, c)
    if unit <= 0 or np.vdot(z, target) <= 0:
        raise ValueError("overlap lost")
    if radial:
        target = target * (unit / np.vdot(z, target))
    b = ((target - c) / unit).ravel()[valid]
    arr = np.zeros(z.size)

    def op(x):
        arr[valid] = x
        y = left(arr.reshape(z.shape)) * weights
        return ((y + tr(y)).ravel()[valid]) / unit + shift * x

    A = LinearOperator((len(b), len(b)), matvec=op, dtype=float)
    q, info = gmres(A, b, restart=iters, rtol=2.0e-5, maxiter=1)
    N = norm(q)
    if not np.isfinite(N):
        raise ValueError("nonfinite")
    arr[valid] = q
    z = sym(z + arr.reshape(z.shape) * min(relax, radius / max(1.0e-15, N)))
    return back(z / norm(z)), [norm(b), N, unit]


def sweep(a, labs, psi, p, cap, w, width, shift, relax, iters, radius, radial):
    n = len(a)
    end = n - width
    R = [None] * (n + 1)
    G = [None] * (n + 1)
    R[n] = eye_env()
    G[n] = eye_env()
    scale = np.array([1, np.sqrt(w), np.sqrt(w), w])
    s = scale * np.array([1, 1 - 2 * p, 1 - 2 * p, 1])
    # An exact memory/time tradeoff. Keep only every B-th right environment
    # for larger inputs. Within a block, regenerate the unmodified suffixes.
    B = 16 if max(u.shape[2] for u in psi) > 26 or os.getenv("LOWMEM") == "1" else 1

    def right_step(k):
        t = a[k].transpose(2, 1, 0)
        R[k] = prop(R[k + 1], t, scale)
        G[k] = over(G[k + 1], t, psi[k].transpose(2, 1, 0), s)

    for k in reversed(range(width, n)):
        right_step(k)
        if k + 1 < n and (k + 1) % B:
            R[k + 1] = G[k + 1] = None
    E = eye_env()
    F = eye_env()
    report = []
    for i in range(end + 1):
        j = i + width
        if R[j] is None:
            hi = min(n, j + B - j % B)
            for k in range(hi - 1, j - 1, -1):
                right_step(k)
        goal = source(F, G[j], psi[i], psi[i + 1] if width == 2 else None, s)
        old = np.tensordot(a[i], a[i + 1], axes=1) if width == 2 else a[i]
        z, log = update(
            old, E, R[j], labs[i], labs[j], goal, w, shift, relax, iters, radius, radial
        )
        G[j] = R[j] = None
        if i == n - 1:
            a[i] = z
            report.append(log + [0])
            break
        tags = join(labs[i], site)
        g, u, labs[i + 1], tail = reduce_right(
            z.reshape(len(tags[0]), -1).T,
            tags,
            cap if width == 2 else len(labs[i + 1][0]),
            1.0e-12,
        )
        a[i] = u.T.reshape(len(labs[i][0]), 4, -1)
        if width == 2:
            a[i + 1] = g.T.reshape(-1, 4, len(labs[i + 2][0]))
        else:
            a[i + 1] = np.tensordot(g.T, a[i + 1], axes=1)
        a[i + 1] /= norm(a[i + 1])
        E = prop(E, a[i], scale)
        F = over(F, a[i], psi[i], s)
        report.append(log + [tail])
    return np.array(report)


def init(n, p, cap, label):
    if label in ("e", "b", "c"):
        q = p if label == "e" else 0.5 - (0.5 - p) * (0.28 if label == "b" else 0.65)
        return seed(n, q, min(Dgs[n], 26), cap)  # Keep the same seed for the D_in=36 control.
    if label in ("D", "E", "G"):
        label = (
            ""
            + label.lower()
            + str(round(p * 100))
            + "n"
            + str(n)
            + "b48_"
            + ("6" if label == "G" else "4")
        )
    return trim(ref(load(label))[0], cap)


def solve(
    n,
    p,
    cap,
    name,
    label="e",
    w=2.1,
    plan="22221111",
    shift=0.02,
    relax=0.8,
    iters=9,
    radius=0.07,
    radial=False,
    checkpoint=False,
):
    tm = time.time()
    print(json.dumps(locals()), flush=True)
    y = init(n, p, cap, label)
    psi = inputs(n, Dgs[n])
    print("0", fmt(check(y, p)), flush=True)
    a, labs = rediscover(y)
    for k, op in enumerate(plan):
        width = int(op)
        logs = sweep(a, labs, psi, p, cap, w, width, shift, relax, iters, radius, radial)
        z = mirror(a) if k % 2 else list(a)
        err = dist(y, z)
        print(
            k + 1,
            fmt(check(z, p)),
            f"{err:.6f}",
            fmt(np.max(logs, axis=0)),
            round(time.time() - tm, 2),
            flush=True,
        )
        psi = mirror(psi)
        a = mirror(a)
        labs = labs[::-1]
        y = z
        if checkpoint and (k + 1) % 2 == 0:
            save(y, name + "_" + str(k + 1))
    save(y, name)
    print("P", fmt(check(ref(y)[0], p)), round(time.time() - tm, 2), flush=True)


if __name__ == "__main__":
    if sys.argv[1].startswith("{"):
        solve(**json.loads(sys.argv[1]))
    else:
        for spec in sys.argv[1:]:
            size, percent, cap, label, w, plan, *options = spec.split("-")
            solve(
                int(size),
                int(percent) / 100,
                int(cap),
                spec,
                label,
                float(w),
                plan,
                **(json.loads(options[0]) if options else {}),
            )
