"""Two-half trace duality on a compact density residual, for the observer only."""

from pathlib import Path
from time import perf_counter
import threading
import numpy as np

from .refine import T, trial, coupled, sharper, layer, cross, protocol
from .early import basis
from .higher import square


def blocks(cores):
    # rows indexed by a Schmidt label i, each other slice a square physical block A_i.
    a = cores[0][0]
    for x in cores[1:]:
        a = (a @ x.reshape(len(x), -1)).reshape(-1, x.shape[2])
    m = len(cores)
    a = a.reshape(*([10] * m), -1)
    for ix, k, perm in basis._blocks(m):
        d = 3**k
        yield a[ix].reshape(*([3] * (2 * k)), -1).transpose(2 * k, *perm).reshape(-1, d, d)


def gram(blocks):
    return sum((x.reshape(len(x), -1).conj() @ x.reshape(len(x), -1).T for x in blocks))


def whiten(blocks, other, ridge):
    # W^{-2}=G is strictly positive with trace one. Choose G proportional
    # to the square root of the reduced residual mass, then add a ridge.
    spectra = []
    for x in blocks:
        m = x.reshape(len(x), -1)
        z = (other @ m).reshape(x.shape)
        mass = sum(b @ a.conj().T for a, b in zip(x, z))
        d, u = np.linalg.eigh((mass + mass.T.conj()) * 0.5)
        spectra.append((np.sqrt(np.maximum(d, 0)), u))
    norm = sum(d.sum() for d, _ in spectra)
    dim = sum(len(d) for d, _ in spectra)
    transformed = []
    for x, (d, u) in zip(blocks, spectra):
        p = (1 - ridge) * d / norm + ridge / dim
        transformed.append(((u / np.sqrt(p)) @ u.conj().T) @ x)
    return gram(transformed)


def bound(err, ridge, sweeps=5):
    left = list(blocks(err[: len(err) // 2]))
    right = list(blocks([a.transpose(2, 1, 0) for a in err[len(err) // 2 :][::-1]]))
    b = gram(right)
    for _ in range(sweeps):
        a = whiten(left, b, ridge)
        b = whiten(right, a, ridge)
    return np.sqrt((a * b).sum().real)


def run(t):
    start = perf_counter()
    a, info = coupled.taylor(8, t, budget=1.0e-13, tol=1.0e-14)
    old = trial(t, 2, 2, 1.0e-8)
    w = coupled.fit(8, t, 0.25, 1.0e-5, 1.0e-6)
    z = trial(t, 2, 2, 1.0e-8, 24)
    sign = coupled.chain_distance(z, coupled.square(w))
    gap = coupled.chain_distance(z, old)
    err, cut = coupled.truncate(sharper.difference(a, list(square(z))), 1.0e-13, ceiling=96)
    for ridge in (0.0003, 0.00003):
        weighted = bound(err, ridge)
        d = (
            np.sqrt(256 * (info["tail"] + info["rounding"] + cut) + weighted)
            + (1 + np.sqrt(2)) * sign
        )
        yield dict(
            t=t,
            ceiling=24,
            ridge=ridge,
            **info,
            sign=sign,
            gap=gap,
            weighted=weighted,
            cut=cut,
            delta=d,
            total=d + gap,
            rss_mib=protocol.rss(),
            cumulative_s=perf_counter() - start,
        )


if __name__ == "__main__":
    layer.threads()
    threading.Thread(target=cross.watchdog, daemon=True).start()
    rows = []
    for row in run(T):
        print(row, flush=True)
        rows.append(row)
        protocol.save(Path(__file__).with_name("paired_weight.csv"), rows)
