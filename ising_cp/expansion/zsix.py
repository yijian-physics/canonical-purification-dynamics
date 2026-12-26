"""Run with OPENBLAS_NUM_THREADS=1. Compile the C++ extension as in README."""

import ctypes as ct
import numpy as np
import time, sys, csv

fn = ct.CDLL("./libzsix.so").run
fn.restype = ct.c_double
fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]


def cov(n):
    U, _, V = np.linalg.svd(np.eye(n) - np.eye(n, k=-1))
    return np.ascontiguousarray(U @ V)


def sam(n, M, seed):
    G = cov(n)
    rs = np.array([n // 8], np.int32)
    rs = rs[rs > 0]
    Y = np.empty((M, len(rs), 3))
    err = fn(n, G.ctypes.data, len(rs), rs.ctypes.data, M, seed, Y.ctypes.data)
    assert err < 1e-6, err
    for r, (w, x, u) in zip(rs, Y.transpose(1, 2, 0)):
        a = (n - r) // 2
        b = a + r
        norm = np.linalg.det(-G[a + 1 : b + 1, a:b])
        K = np.average(x, weights=w)
        eK = np.std((x - K) * w, ddof=1) / M**0.5 / w.mean()
        yield (
            n,
            r,
            M,
            seed,
            norm,
            w.mean(),
            w.std(ddof=1) / M**0.5,
            K,
            eK,
            np.average(u, weights=w),
            np.std((u - np.average(u, weights=w)) * w, ddof=1) / M**0.5 / w.mean(),
            err,
        )


if __name__ == "__main__":
    t = time.time()
    with open(sys.argv[1], "w") as f:
        writer = csv.writer(f)
        writer.writerow("N,r,samples,seed,C0,C_MC,C_SE,K,K_SE,K6,K6_SE,worst_diag".split(","))
        for item in sys.argv[2:]:
            n, M = map(int, item.split(","))
            for row in sam(n, M, 8710264 + n):
                writer.writerow(row)
                f.flush()
                print("%.3fs" % (time.time() - t), *row, flush=True)
