"""Three-point and mixed four-point correlators for X noise."""

from xmean import read, g, save, Path, np, X, Z, I
import sys

A, B, Q, P = [np.kron(u, v) for u, v in ((X, I), (I, X), (Z, Z), (X, X))]


def step(t, e, o=None):
    # t is physical, left, right
    if o is None:
        u = t
    else:
        u = (o @ t.reshape(4, -1)).reshape(t.shape)
    return t.transpose(2, 0, 1).reshape(t.shape[2], -1) @ (e @ u).reshape(-1, t.shape[-1])


def fields(y):
    t = [np.ascontiguousarray(a.transpose(1, 0, 2)) for a in y]
    l = [np.ones((1, 1))]
    r = [np.ones((1, 1))]
    for a in t:
        l.append(step(a, l[-1]))
    for a in t[::-1]:
        r.append(step(a.transpose(0, 2, 1), r[-1]))
    r = r[::-1]

    def op(d):
        i = min(d)
        j = max(d)
        e = l[i]
        for k in range(i, j + 1):
            e = step(t[k], e, d.get(k))
        return np.vdot(e, r[j + 1]) / l[-1].item()

    return op


def gather(label, n, roots="roots"):
    v = g(n)
    op = fields(read(Path(roots) / (label + ".npz")))
    rows = []
    fourrows = []
    for r in [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]:
        if r > n // 2:
            continue
        for o in range(-min(4, n // 16), min(4, n // 16)):
            i = (n - r) // 2 + o
            j = i + r
            spin = op({i: A, j: B})
            C = np.linalg.det(-v[i + 1 : j + 1, i:j])
            for what, field in [("QZ", Q), ("QX", P)]:
                one = lambda k: op({k: field})
                corr = op({i: field, j: field}) - one(i) * one(j)
                zz = -v[i, j] * v[j, i]
                for d in [r // 2, r // 4]:
                    k = i + d
                    T = op({i: A, j: B, k: field}) - spin * one(k)
                    exact = (
                        np.linalg.det(
                            -v[
                                np.ix_(
                                    [m for m in range(i + 1, j + 1) if m != k],
                                    [m for m in range(i, j) if m != k],
                                )
                            ]
                        )
                        - C * v[k, k]
                    )
                    pref = d * (r - d) / r**2
                    rows.append(
                        dict(
                            label=label,
                            n=n,
                            r=r,
                            offset=o,
                            frac=d / r,
                            O=what,
                            B=spin,
                            C0=C,
                            G=corr,
                            ZZ=zz,
                            T=T,
                            XXZ=exact,
                            ratio=pref * T / spin / np.sqrt(corr) if corr > 0 else np.nan,
                            ref=pref * exact / C / np.sqrt(zz),
                        )
                    )
    for a in (n // 32, n // 16, n // 8):
        for b in (a // 2, a, 2 * a, 4 * a):
            if b < 2 or 2 * a + b > n * 3 // 4:
                continue
            i = (n - 2 * a - b) // 2
            j = i + a
            k = j + b
            l = k + a
            s = np.r_[i:j, k:l]
            C = np.linalg.det(-v[np.ix_(s + 1, s)])
            ab = op({i: A, j: B})
            cd = op({k: A, l: B})
            ref = np.linalg.det(-v[i + 1 : j + 1, i:j]) * np.linalg.det(-v[k + 1 : l + 1, k:l])
            fourrows.append(
                dict(
                    label=label,
                    n=n,
                    a=a,
                    b=b,
                    cross=(a / (a + b)) ** 2,
                    F=op({i: A, j: B, k: A, l: B}),
                    F0=C,
                    abab=op({i: A, j: B, k: A, l: B}) / ab / cd,
                    abba=op({i: A, j: B, k: B, l: A}) / ab / cd,
                    aabb=op({i: A, j: A, k: B, l: B}) / op({i: A, j: A}) / op({k: B, l: B}),
                    ref=C / ref,
                )
            )
    return rows, fourrows


if __name__ == "__main__":
    import pandas as pd

    for lbl in sys.argv[1:]:
        p, s = lbl.split(":")
        rr = []
        ff = []
        for n in (64, 128, 256):
            t, q = gather(p + str(n) + s, n)
            rr += t
            ff += q
            df = pd.DataFrame(t)
            print(
                p,
                n,
                df[df.frac == 0.5]
                .groupby(["O", "r"])[["ratio", "ref", "G"]]
                .mean()
                .round(6)
                .to_string(),
                flush=True,
            )
            print(pd.DataFrame(q).round(6).to_string(index=False), flush=True)
            save(rr, p + "_ope.csv")
            save(ff, p + "_four.csv")
