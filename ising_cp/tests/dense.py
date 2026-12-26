"""Independent eight-spin diagonalization versus the three SIIP routes."""

import os
import sys
import tempfile
from pathlib import Path

for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import invoke, CODE

sys.path.insert(0, str(CODE))
from renyi2 import calc

N = 8
basis = np.arange(1 << N)
mask = lambda i: 1 << (N - i - 1)
flip = basis ^ mask(3) ^ mask(4)


def ground():
    h = np.diag(2 * np.bitwise_count(basis).astype(float) - N)
    for i in range(N - 1):
        h[basis, basis ^ mask(i) ^ mask(i + 1)] = -1
    values, vectors = eigh(h, subset_by_index=(0, 0))
    np.testing.assert_allclose(
        values[0], -2 * np.sin(np.pi * (2 * np.arange(N) + 1) / (4 * N + 2)).sum()
    )
    return vectors[:, 0]


def channel(psi, axis, p):
    rho = np.outer(psi, psi)
    for j in range(N):
        if axis == "X":
            f = basis ^ mask(j)
            rot = rho[np.ix_(f, f)]
        else:
            signs = 1.0 - 2 * ((basis & mask(j)) != 0)
            rot = signs[:, None] * rho * signs[None, :]
        rho = (1 - p) * rho + p * rot
    return rho


def exact_root(rho):
    e, v = eigh(rho)
    if e.min() < -1e-12:
        raise ValueError("Non-positive reference density matrix")
    return (v * np.sqrt(e.clip(0))) @ v.T


def contract(path):
    with np.load(path) as f:
        u = np.ones((1, 1))
        for i in range(N):
            t = f[f"arr_{i}"]
            u = (u @ t.reshape(len(t), -1)).reshape(-1, t.shape[-1])
    # Convert interleaved physical indices into matrix row and column indices.
    m = (
        u.reshape((2, 2) * N)
        .transpose(*range(0, 2 * N, 2), *range(1, 2 * N, 2))
        .reshape(2**N, -1)
    )
    rev = np.array([int(f"{j:08b}"[::-1], 2) for j in basis])
    y = m + m[np.ix_(rev, rev)]
    return y / np.linalg.norm(y)


def as_mps(psi):
    a = psi.reshape(1, -1)
    mps = []
    for _ in range(N - 1):
        u, s, v = np.linalg.svd(a.reshape(2 * a.shape[0], -1), full_matrices=False)
        mps.append(u.reshape(-1, 2, len(s)))
        a = s[:, None] * v
    return mps + [a.reshape(-1, 2, 1)]


def affinity(y):
    return np.vdot(y, y[np.ix_(flip, flip)])


def validate(folder):
    psi = ground()
    clean = psi @ psi[flip]
    for p, expected in [(0.0, clean**2), (0.5, clean)]:
        np.testing.assert_allclose(
            affinity(exact_root(channel(psi, "Z", p))), expected, atol=2e-7
        )
    for label, axis, p in [
        ("u8_s2", "X", 0.25),
        ("k8_4", "Z", 0.25),
        ("h48n8b32", "Z", 0.48),
        ("h45n8b32", "Z", 0.45),
        ("h40n8b32", "Z", 0.4),
    ]:
        rho = channel(psi, axis, p)
        exact = exact_root(rho)
        approx = contract(folder / "roots" / (label + ".npz"))
        error = np.linalg.norm(approx - exact)
        err_g = abs(affinity(approx) - affinity(exact))
        print(f"{label:11}   Frobenius error {error:.7g}    |delta G| {err_g:.7g}")
        np.testing.assert_allclose(approx, approx.T, atol=1e-10)
        if not (error < 0.005 and err_g < 0.00005):
            raise AssertionError(f"{label} differs from dense reference")
        if axis == "Z":
            np.testing.assert_allclose(
                calc(as_mps(psi), p), affinity(rho) / np.vdot(rho, rho), atol=1e-12, rtol=0
            )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "roots").mkdir()
        (folder / "logs").mkdir()
        invoke(folder, "x", CODE / "xb/run.py", 8, 20, 24, "u8", axis="X", lowmem=True)
        invoke(
            folder,
            "z",
            CODE / "simulate.py",
            8,
            24,
            "k8",
            '{"shift":0.05,"relax":0.85,"iters":10,"sweeps":4,"reflect":true,"forward":0.01,"fiters":8}',
        )
        invoke(folder, "strong", CODE / "production.py", 8, 32, "h", lowmem=True)
        validate(folder)
