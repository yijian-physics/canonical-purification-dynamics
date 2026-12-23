"""Convert the independently prepared dense roots to shared spatial inputs."""

import sys
import numpy as np
from scipy.linalg import svd
from .common import DATA, save, file, matrix, bond, sha
from .ref import target


def convert(y, tol=1e-5):
    n = len(y).bit_length() - 1
    m = (
        y.reshape((2,) * (2 * n))
        .transpose(*[i for j in range(n) for i in (j, n + j)])
        .reshape(4, -1)
    )
    a = []
    for _ in range(n - 1):
        u, s, v = svd(m, full_matrices=False, check_finite=False)
        k = max(1, len(s) - int(np.sum(np.cumsum(s[::-1] ** 2) < tol**2 / (n - 1))))
        a.append(u[:, :k].copy().reshape(-1, 4, k))
        m = (v[:k] * s[:k, None]).reshape(4 * k, -1)
    a.append(m.reshape(-1, 4, 1) / np.linalg.norm(m))
    return a


def prepare(n):
    data = {}
    for k in ("10", "11", "00", "01"):
        c = f"A{n}-{k}"
        y = target(c, 0)
        z = convert(y)
        err = float(np.linalg.norm(matrix(z) - y))
        assert err < 1.1e-5
        file(c).parent.mkdir(exist_ok=True, parents=True)
        np.savez(file(c), *z)
        b = "B" + c[1:]
        assert np.allclose(y, target(b, 0), atol=1e-12, rtol=0)
        file(b).write_bytes(file(c).read_bytes())
        data[k] = dict(bond=bond(z), error=err, digest=sha(file(c)))
        print(c, data[k], flush=True)
        del y
    save(DATA / f"prep{n}.json", data)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        prepare(int(n))
