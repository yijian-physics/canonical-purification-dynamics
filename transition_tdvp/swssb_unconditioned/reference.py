"""Full-word continuous-time SWSSB reference on a periodic ring.

The only physical input to the generator is the pair and triple transition
tables. Site zero is the most significant bit. All 2**n words are retained.
"""

from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import kl_div

from ..swssb_tables import ABSORB, SCRAMBLE


EDGE_SEED = {"edges": 0.25, "fair_edges": 0.5, "seeded": 1.0}


def initial(n, density=0.5):
    """Bernoulli or filled product, fair dimers, or a ring of random edge flips."""
    if not isinstance(n, (int, np.integer)) or n < 3:
        raise ValueError("the ring needs at least three sites")
    if density == "pair":
        # Only sites 0 and n//2 share a noisy bit. Every other bit is fair.
        opposite = np.array([[0.45, 0.05], [0.05, 0.45]])
        law = np.ones((2,) * n) / 2**(n - 2)
        np.moveaxis(law, (0, n // 2), (-2, -1))[:] *= opposite
        return law.ravel()
    if density in EDGE_SEED:
        bias = EDGE_SEED[density]
        law = np.zeros(2**n)
        law[0], law[2 ** (n - 1)] = 1 - bias, bias
        law = law.reshape((2,) * n)
        for j in range(n):
            law = (law + np.flip(law, axis=(j, (j + 1) % n))) / 2
        return law.ravel()
    if density == "dimer":
        if n % 2:
            raise ValueError("the dimer product needs an even number of sites")
        local = [0.5, 0.0, 0.0, 0.5]
        copies = n // 2
    else:
        p = 1.0 if density == "filled" else float(density)
        if not 0.0 <= p <= 1.0:
            raise ValueError("expected a Bernoulli density in [0,1]")
        local = [1.0 - p, p]
        copies = n
    law = np.ones(1)
    for _ in range(copies):
        law = np.kron(law, local)
    return law


@lru_cache(maxsize=1)
def _mean_event(n, alpha):
    """Column-stochastic mean M of n single events, generator n*(M-I)."""
    if not 0 <= alpha <= 1:
        raise ValueError("expected a scrambling probability in [0,1]")
    event = (1 - alpha) * np.kron(ABSORB, np.eye(2)) + alpha * SCRAMBLE
    dst, src = np.nonzero(event)
    weights = np.repeat(event[dst, src] / n, 2 ** (n - 3))
    words = np.arange(2**n, dtype=np.int32).reshape((2,) * n)
    total = csr_matrix((words.size, words.size), dtype=float)
    for j in range(n):
        sites = ((j - 1) % n, j, (j + 1) % n)
        # Within each column the exterior word stays fixed, even at the seam.
        table = np.moveaxis(words, sites, (0, 1, 2)).reshape(8, -1)
        rows, cols = table[dst].ravel(), table[src].ravel()
        total += csr_matrix((weights, (rows, cols)), shape=total.shape)
    return total


def _advance(event, law, mean):
    """Poisson uniformization over the entire interval, without clock splitting."""
    parts = max(1, int(np.ceil(mean / 32.0)))
    mu = mean / parts
    for _ in range(parts):
        term = law
        weight = np.exp(-mu)
        result = weight * term
        k = 0
        # Past the mode the omitted mass is at most a geometric tail. An
        # L1 tail of 1e-30 affects the vector of square roots by at most 1e-15.
        while k + 1 <= mu or weight * mu > 1e-30 * (k + 1 - mu):
            k += 1
            term = event @ term
            weight *= mu / k
            result += weight * term
        law = result / result.sum()
    return law


def populations(n, alpha, times, density=0.5):
    """Yield full distributions at the requested times in the supplied order."""
    p = initial(n, density)
    times = tuple(float(t) for t in times)
    if any(t < 0 or not np.isfinite(t) for t in times):
        raise ValueError("times must be finite and nonnegative")
    if not 0 <= alpha <= 1:
        raise ValueError("expected a scrambling probability in [0,1]")
    if any(b < a for a, b in zip(times, times[1:])):
        grid, indices = np.unique(times, return_inverse=True)
        saved = list(populations(n, alpha, grid, density))
        for i in indices:
            yield saved[i].copy()
        return
    previous = 0.0
    for t in times:
        if t > previous:
            p = _advance(_mean_event(n, alpha), p, n * (t - previous))
        yield p.copy()
        previous = t


def cmi(p, n, center, radius, support=1):
    """I(A:E | B) in nats for a centered A and radius sites on either side.

    E includes every physical site outside A and the two buffers. The KL
    form avoids subtracting four nearly equal extensive entropies.
    """
    if not all(isinstance(i, (int, np.integer)) for i in (n, center, radius, support)):
        raise ValueError("integer site, support and radius required")
    if support not in (1, 3) or radius < 0 or support + 2 * radius > n:
        raise ValueError("support must have length 1 or 3 and the buffer must fit")
    p = np.asarray(p, dtype=float)
    if p.size != 2**n or np.any(p < 0) or not np.isclose(p.sum(), 1, rtol=1e-10, atol=0):
        raise ValueError("expected a normalized nonnegative distribution")
    first = center - support // 2 - radius
    axes = [(first + j) % n for j in range(n)]
    ordered = p.reshape((2,) * n).transpose(axes)
    block = ordered.reshape(2**radius, 2**support, 2**radius, -1)
    joint = block.transpose(1, 0, 2, 3).reshape(2**support, 4**radius, -1)
    ab = joint.sum(axis=2, keepdims=True)
    b = ab.sum(axis=0, keepdims=True)
    given_b = np.divide(ab, b, out=np.zeros_like(ab), where=b > 0)
    product = given_b * joint.sum(axis=0, keepdims=True)
    return max(0.0, float(kl_div(joint, product).sum()))
