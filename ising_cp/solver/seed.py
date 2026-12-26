"""Alternative initialization near complete dephasing. Even projection applied to both indices."""

from simulate import *
from mirror import add


def seed(n, p, D, cap):
    y = inputs(n, D)
    a = []
    b = []
    t = min((1 - 2 * p) * 0.82, 0.98 / n**0.5)
    for k, u in enumerate(y):
        d = np.zeros((len(u), 4, u.shape[2]))
        d[:, 0] = u[:, 0]
        d[:, 3] = u[:, 1]
        a.append(d)
        # track parity of mismatches
        z = np.empty((len(u), 2, 4, u.shape[2], 2))
        for i in range(4):
            f = (i // 2) ^ (i % 2)
            z[:, :, i] = (
                u[:, None, i // 2, :, None] * np.eye(2)[:, np.arange(2) ^ f][:, None, :] * t**f
            )
        if k == 0:
            z = z[:, :1]
        if k == n - 1:
            z = z[:, :, :, :, :1]
        b.append(z.reshape(len(z) * z.shape[1], 4, -1))
    ev = np.ones(1)
    for u in y:
        ev = ev @ u[:, 0]
    a[0] *= np.sign(ev.item()) * 0.5
    b[0] *= np.sign(ev.item()) * 0.25
    c = [u[:, [0, 2, 1, 3]] for u in b]
    return trim(add(a, add(b, c)), cap)


def main(n, percent, cap):
    p = percent * 0.01
    D = {12: 20, 32: 16, 64: 18, 128: 22, 256: 26}[n]
    name = f"e{percent}n{n}b{cap}"
    y = seed(n, p, D, cap)
    save(y, name)
    simulate(
        n, cap, name, p=p, sweeps=4, shift=0.025, relax=0.8, iters=10, source=name, reflect=True
    )
    for suf in ["", "_1", "_2", "_3"]:
        (OUT / (name + suf + ".npz")).unlink(missing_ok=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
