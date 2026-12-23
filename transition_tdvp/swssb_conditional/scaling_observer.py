"""Exact stationary score, defect-count bounds and independent Poisson simulation."""

import ctypes
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.stats import beta

OUT = Path(__file__).with_name("results")
MARKS = (0.0, 0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def count_pmf(cores):
    """Born probability law of total defect count, independent of storage order."""
    env = np.ones((1, 1, 1))
    for core in cores:
        a, b = core[:, 0], core[:, 1]
        z, o = a.T @ env @ a, b.T @ env @ b
        env = np.zeros((len(env) + 1, z.shape[1], z.shape[2]))
        env[:-1] += z
        env[1:] += o
    pmf = np.maximum(env[:, 0, 0], 0)
    return pmf / pmf.sum()


def stable_distance(a, b):
    """Frobenius distance between tensor trains, stable near equal amplitudes."""
    # Left-to-right QR of the exact TT difference. Rounding the overlap to one
    # would erase roundoff-scale evidence on the stationary benchmark.
    delta = [np.concatenate((a[0], -b[0]), axis=2)]
    for x, y in zip(a[1:-1], b[1:-1]):
        z = np.zeros((len(x) + len(y), 2, x.shape[-1] + y.shape[-1]))
        z[: len(x), :, : x.shape[-1]] = x
        z[len(x) :, :, x.shape[-1] :] = y
        delta.append(z)
    delta.append(np.concatenate((a[-1], b[-1]), axis=0))
    carry = np.ones((1, 1))
    for core in delta[:-1]:
        x = (carry @ core.reshape(len(core), -1)).reshape(-1, core.shape[-1])
        carry = np.linalg.qr(x, mode="r")
    return float(np.linalg.norm(carry @ delta[-1].reshape(len(delta[-1]), -1)))


@lru_cache(None)
def load_sampler():
    src = Path(__file__).with_name("scaling_mc.c")
    with tempfile.TemporaryDirectory(prefix="swssb-physical-") as build:
        library = Path(build) / "poisson.so"
        subprocess.run(
            ["cc", "-O3", "-std=c99", "-shared", "-fPIC", str(src), "-o", str(library)],
            check=True,
        )
        obj = ctypes.CDLL(str(library))
    obj.advance.argtypes = [
        np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS"),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS"),
        ctypes.c_uint64,
    ]
    obj.advance.restype = None
    return obj


def independent_histograms(n, alpha, prep, samples, seed, marks=MARKS, statistic=None):
    if (
        n < 3
        or prep not in ("uniform", "pairs")
        or prep == "pairs"
        and n % 2
        or not 0 <= alpha <= 1
        or samples < 2
    ):
        raise ValueError("invalid ring, rate, preparation or sample count")
    if any(t < 0 or not np.isfinite(t) for t in marks) or any(
        b <= a for a, b in zip(marks, marks[1:])
    ):
        raise ValueError("expected finite increasing observation times")
    rng = np.random.default_rng(seed)
    words = rng.integers(
        2, size=(samples, n if prep == "uniform" else n // 2), dtype=np.uint8
    )
    if prep == "uniform":
        words[:, -1] = 1 ^ np.bitwise_xor.reduce(words[:, :-1], axis=1)
    elif prep == "pairs":
        words = np.repeat(words, 2, axis=1)
    else:
        raise ValueError(prep)
    out, last = {}, 0.0
    for t in marks:
        if t > last:
            counts = rng.poisson((t - last) * n, size=samples).astype(np.int64)
            load_sampler().advance(
                words, samples, n, alpha, counts, rng.bit_generator.random_raw()
            )
        out[str(float(t))] = (
            np.bincount(words.sum(axis=1).astype(int), minlength=n + 1).tolist()
            if statistic is None
            else statistic(words)
        )
        last = t
    return out


def witness(hist, pmf, point_risk=1e-9):
    """Conservative signed-root lower bound from exact TT and sampled count law.

    Clopper-Pearson confidence intervals cover every bin simultaneously via a
    union bound. The CDF witness tests each threshold with the binary Hellinger
    distance. The PMF witness sums squared distances to individual intervals.
    """
    hist = np.asarray(hist)
    m = hist.sum()
    d = point_risk / (4 * len(hist))

    def intervals(k):
        lo = beta.ppf(d, np.maximum(k, 1), m - k + 1)
        hi = beta.isf(d, k + 1, np.maximum(m - k, 1))
        return np.where(k == 0, 0, lo), np.where(k == m, 1, hi)

    def distance(q, lo, hi):
        return np.sqrt(np.clip(q, lo, hi)) - np.sqrt(q)

    lo, hi = intervals(hist)
    bins = np.linalg.norm(distance(pmf, lo, hi))
    cdf = np.clip(np.cumsum(pmf), 0, 1)
    lo, hi = intervals(np.cumsum(hist))
    closest = np.clip(cdf, lo, hi)
    binary = np.hypot(
        np.sqrt(cdf) - np.sqrt(closest), np.sqrt(1 - cdf) - np.sqrt(1 - closest)
    )
    return float(max(bins, binary.max()))


def mc_file(n, alpha, prep, samples):
    return OUT / f"scaling_mc_n{n}_a{alpha:g}_{prep}_m{samples}.json"


def make_references(sizes, rates, preps, samples, marks):
    for n, alpha, prep in product(sizes, rates, preps):
        file = mc_file(n, alpha, prep, samples)
        seed = 607_171 + n * 31 + int(round(alpha * 1000)) * 101 + (prep == "pairs")
        data = dict(
            n=n,
            alpha=alpha,
            prep=prep,
            samples=samples,
            seed=seed,
            hist=independent_histograms(n, alpha, prep, samples, seed, marks),
        )
        file.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        print(file.name, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=[32, 64, 128, 256])
    p.add_argument(
        "--rates", nargs="+", type=float, default=[0.05, 0.15, 0.30, 0.44, 0.8, 1.0]
    )
    p.add_argument("--preps", nargs="+", default=["uniform", "pairs"])
    p.add_argument("--samples", type=int, default=32768)
    p.add_argument("--time", type=float, default=8.0)
    args = p.parse_args()
    make_references(
        args.sizes,
        args.rates,
        args.preps,
        args.samples,
        [t for t in MARKS if t <= args.time],
    )
