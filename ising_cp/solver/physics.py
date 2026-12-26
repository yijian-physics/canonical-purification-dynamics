from entropy import *
from observe import covariance


def gs(n):
    q = (1.0 - np.linalg.svd(covariance(n)[: n // 2, : n // 2], compute_uv=False)).clip(0) / 2
    z = np.r_[q, 1 - q]
    z = z[z > 1e-15]
    return float(-z @ np.log(z))


def dist(y, z):
    # Evaluate by stable QR of the difference.
    a = y[0]
    b = z[0]
    s = np.concatenate([a, -b], axis=2).reshape(4, -1)
    r = np.linalg.qr(s, mode="r")
    for i, (a, b) in enumerate(zip(y[1:], z[1:])):
        x = r[:, : len(a)] @ a.reshape(len(a), -1)
        w = r[:, len(a) :] @ b.reshape(len(b), -1)
        x = x.reshape(-1, a.shape[2])
        w = w.reshape(-1, b.shape[2])
        if i == len(y) - 2:
            return float(np.linalg.norm(x + w))
        r = np.linalg.qr(np.hstack([x, w]), mode="r")


def report(prefix):
    last = None
    for n in [12, 16, 32, 64, 128, 256]:
        name = prefix + str(n)
        s = name + "_s2"
        if not (OUT / (s + ".npz")).exists():
            continue
        t = entropy(load(s))
        b = gs(n)
        w = dist(load(s), load(name + "_s1"))
        y = entropy(load("u" + str(n) + "_s2" if prefix == "a" else name))
        diff = dist(load(s), load("u" + str(n) + "_s2")) if prefix in ("v", "a") else 0.0
        print(
            s,
            "S=%.7f   Sin=%.7f    delta=%.7f   slope=%.6f   drift=%.6f   dS_pre=%.6f    diff=%.6f"
            % (
                t,
                b,
                t - b,
                (t - last) / np.log(2) if last is not None and n > 16 else 0.0,
                w,
                t - y,
                diff,
            ),
        )
        last = t


if __name__ == "__main__":
    for prefix in sys.argv[1:]:
        report(prefix)
