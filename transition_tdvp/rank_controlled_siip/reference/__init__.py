"""Observer-only signed global distances at V = 0.5. No optimizer imports."""

from functools import lru_cache
import numpy as np
from ...dynamical_markov.spatial_reference import chain_distance
from ...scaling_adaptive_siip import prefix
from . import basis, coupled, short

MATCH = 0.024736842105263158


@lru_cache(maxsize=2)
def dense_density(m, t, budget=1.0e-15):
    # Duhamel remainder with contractive semigroup and bounded Taylor step.
    a, _, _ = coupled.degree(m, t, budget)
    steps = max(1, int(np.ceil(a / 3)))
    h = t / steps
    _, k, tail = coupled.degree(m, h, budget / steps)
    apply = basis._step(m, 0.5)
    y = np.array(1.0, complex)
    for _ in range(m):
        y = np.multiply.outer(y, basis._VAC)
    for _ in range(steps):
        z = y
        for j in range(k, 0, -1):
            z = y + (h / j) * apply(z)
        y = z
    return y, (1 + tail) ** (steps - 1) * steps * tail


def dense_target(m, t, done, partial):
    y, err = dense_density(m, t)
    p = np.zeros(m)
    p[:done] = -np.expm1(-t)
    if done < m:
        p[done] = partial
    y = basis.bath(y, p)
    out = np.empty_like(y)
    negative = 0.0
    skew = 0.0
    for ix, k, perm in basis._blocks(m):
        u = y[ix].reshape((3,) * (2 * k)).transpose(perm).reshape((3**k,) * 2)
        skew += np.linalg.norm(u - u.T.conj()) ** 2
        w, v = np.linalg.eigh((u + u.T.conj()) / 2)
        negative += -w.clip(max=0.0).sum()
        z = (v * np.sqrt(w.clip(min=0.0))) @ v.conj().T
        out[ix] = (
            z.reshape((3,) * (2 * k)).transpose(np.argsort(perm).astype(int)).reshape((9,) * k)
        )
    if abs(basis.trace(y) - 1) > 1.0e-10 or skew > 1.0e-20 or negative > 1.0e-10:
        raise ArithmeticError("density observer error")
    # Orthogonal Hermitian projection can only decrease Frobenius error.
    radius = np.sqrt((2**m) * err + negative)
    cores = basis.to_tt(out, tol=1.0e-10)
    recovered = np.ones((1, 1))
    for x in cores:
        recovered = (recovered @ x.reshape(len(x), -1)).reshape(-1, x.shape[-1])
    cut = np.linalg.norm(recovered.ravel() - out.ravel())
    return basis.embed(cores), radius + cut


def kind(n, t):
    if n <= 11:
        return "dense Taylor"
    if t <= MATCH:
        return "prefix"
    if n == 17 and 0.04 < t <= 0.2:
        return "coupled Taylor"
    return "trajectory"


@lru_cache(maxsize=2)
def target(n, t, done=0, partial=0.0):
    """Physical reference MPO and analytic bound before a separate numerical guard."""
    m = n // 2
    if (
        n % 2 == 0
        or n < 5
        or t < 0
        or not 0 <= done <= m
        or not 0 <= partial <= 1
        or (done == m and partial)
    ):
        raise ValueError("invalid trajectory")
    method = kind(n, t)
    if method == "dense Taylor":
        return dense_target(m, t, done, partial)
    if method == "coupled Taylor" and done == 0 and partial == 0:
        z, info = coupled.certify(m, t)
        return basis.embed(z), info["radius"]
    radius = prefix.radius if method == "prefix" else short.radius
    return prefix.reference(n, t, done, partial), radius(n, t)


def score(y, t, done=0, partial=0.0):
    """Return signed error and additive radius. Caller must add the numerical guard."""
    ref, r = target(len(y), float(t), done, float(partial))
    return chain_distance(y, ref), r
