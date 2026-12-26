"""Four chiral Majorana diagnostic. See ../docs/notes_xwick.md."""

from xstrings import *

V = -1j * par @ Xi


def J(i, j):
    return {i: (Xi - V) / np.sqrt(2), j: (Xi + V) / np.sqrt(2), **D(i + 1, j)}


def realval(y, ev, ops):
    l, r = ev
    i = min(ops)
    j = max(ops) + 1
    a = l[i]
    for k in range(i, j):
        a = transfer(a, y[k], ops.get(k))
    return float(((a * r[j]).sum() / l[-1].item()).real)


def run(sizes=(64, 128, 256)):
    out = []
    for n in sizes:
        g = covariance(n)

        def f0(i, j):
            return (g[i, j] - g[j, i]) / 2

        for t, suffix in [("x", "_4"), ("a", "_s2"), ("u", "_s2")]:
            name = f"{t}{n}{suffix}"
            y = project(load(name))[0]
            ev = environments(y)

            def f(i, j):
                return realval(y, ev, J(i, j))

            for L in [n // 8, n // 4]:
                for h in [n // 32, n // 16, n // 8]:
                    i, j, k, l = n // 2 - L - h, n // 2 - h, n // 2 + h, n // 2 + L + h
                    m = realval(y, ev, {**J(i, j), **J(k, l)}) / f(i, j) / f(k, l)

                    def ratio(z):
                        return 1 + (z(i, l) * z(j, k) - z(i, k) * z(j, l)) / z(i, j) / z(k, l)

                    w = ratio(f)
                    r = ratio(f0)
                    out.append(
                        dict(root=name, n=n, i=i, j=j, k=k, l=l, L=L, h=h, ratio=m, wick=w, ref=r)
                    )
                    print(name, L, h, round(m, 5), round(w, 5), round(r, 5), flush=True)
    dump(out, "xwick")


if __name__ == "__main__":
    run()
