from core import *


def spectrum(y):
    # Canonicalize across the midpoint.
    k = len(y) // 2

    def env(t):
        r = np.ones((1, 1))
        for a in t:
            x = np.tensordot(r, a, axes=1)
            r = np.linalg.qr(x.reshape(-1, x.shape[2]), mode="r")
        return r

    l = env(y[:k])
    r = env([a.transpose(2, 1, 0) for a in y[k:][::-1]])
    d = np.linalg.svd(l @ r.T, compute_uv=False)
    return d**2 / (d @ d)


def entropy(y):
    q = spectrum(y)
    q = q[q > 1e-18]
    return float(-q @ np.log(q))


if __name__ == "__main__":
    for f in sys.argv[1:]:
        y = load(f)
        print(f, entropy(y), spectrum(y)[:4], flush=True)
