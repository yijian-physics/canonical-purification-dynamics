"""Two-source sampling of the signed root distance between ordinary MPS trains.

The linear population observer is independent of the rotation fit. Its
sequential law uses normalized nonnegative child weights and reports material
positivity repairs. Sampling intervals do not cover population solver error.
"""

import numpy as np

from .reference import EDGE_SEED

from .lift import clock
from .plain_mps import MPS


def initial_population(n, density=0.5, cap=24):
    """L2-normalized probability train for the same product as the amplitude."""
    if density in EDGE_SEED:
        p = MPS(n, 0.0, cap)
        p._edge_seed(density, linear=True)
        return p
    if density == "filled":
        density = 1.0
    if density == "dimer":
        return MPS(n, density, cap)
    if not 0 <= density <= 1:
        raise ValueError("invalid product density")
    p = MPS(n, cap=cap)
    local = np.array([1.0 - density, density])
    local /= np.linalg.norm(local)
    p.tensors = [local.copy().reshape(1, 2, 1) for _ in range(n)]
    return p


def advance_population(state, alpha, dt, offset=0):
    """Symmetric physical sweep, independent of all root or sign data."""
    kernel = clock(alpha, dt / 2)
    for order in (range(state.n), reversed(range(state.n))):
        for j in order:
            state.apply((j + offset) % state.n, 0, 0, lambda _: kernel)


class _Law:
    """Sequential samples or log-likelihoods, with digits in physical order."""

    def __init__(self, state, linear):
        self.n, self.order = state.n, state.order
        self.linear = linear
        # Avoid gauge changes to either input even in repeated in-run scoring.
        self.cores = list(state.tensors)
        self.right = [None] * self.n
        tail = np.ones(1)
        for j in reversed(range(self.n)):
            a = self.cores[j]
            d, _, r = a.shape
            if linear:
                self.right[j] = tail
                tail = a.sum(axis=1) @ tail
                norm = np.linalg.norm(tail)
                if norm == 0 or not np.isfinite(norm):
                    raise ArithmeticError("invalid population suffix")
                tail /= norm
            elif j:
                q, m = np.linalg.qr(a.reshape(d, 2 * r).T)
                self.cores[j] = q.T.reshape(-1, 2, r)
                self.cores[j - 1] = self.cores[j - 1] @ m.T
        if linear and tail[0] <= 0:
            raise ArithmeticError("nonpositive total population")

    def paths(self, words, rng=None):
        """Draw into words when rng is supplied, otherwise read fixed words."""
        m = len(words)
        env = np.ones((m, 1))
        logp = np.zeros(m)
        clip = dead = 0
        for j, site in enumerate(self.order):
            a = self.cores[j]
            nodes = (env @ a.reshape(len(a), -1)).reshape(m, 2, -1)
            if self.linear:
                masses = nodes.reshape(2 * m, -1) @ self.right[j]
                masses = masses.reshape(m, 2)
                left, right = masses.T
                clip += np.count_nonzero(
                    np.minimum(left, right) < -1e-12 * np.maximum(abs(left), abs(right))
                )
                np.maximum(masses, 0.0, out=masses)
            else:
                masses = np.einsum("msb,msb->ms", nodes, nodes)
            denom = masses[:, 0] + masses[:, 1]
            if np.any(denom == 0):
                empty = denom == 0
                dead += np.count_nonzero(empty)
                masses[empty] = 0.5
                denom[empty] = 1.0
            if rng is not None:
                words[:, site] = rng.random(m) < masses[:, 1] / denom
            bit = words[:, site]
            chosen = np.where(bit, masses[:, 1], masses[:, 0])
            with np.errstate(divide="ignore"):
                logp += np.log(chosen / denom)
            env = np.where(bit[:, None], nodes[:, 1], nodes[:, 0])
            norm = np.sqrt(np.einsum("mb,mb->m", env, env))
            env /= np.where(norm > 0, norm, 1)[:, None]
        sign = np.ones(m) if self.linear else np.sign(env[:, 0])
        return logp, sign, clip, dead


def score(state, population, samples=8192, seed=0, *, x_is_population=False, batch=2048):
    """Estimate ||x−sqrt(p)|| with half the draws from each normalized law.

    For reference refinement set x_is_population=True to compare two positive
    population roots. The two-standard-error interval is for the sampled
    squared loss, transformed back to the L2 scale.
    """
    if state.n != population.n or samples < 4 or samples % 2 or batch < 1:
        raise ValueError("expected equal sizes, even sample count >=4 and positive batch")
    x, p = _Law(state, x_is_population), _Law(population, True)
    rng = np.random.default_rng(seed)
    half = samples // 2
    losses = np.empty((2, half))
    clipped = zero = 0
    for k, (source, other) in enumerate(((x, p), (p, x))):
        for start in range(0, half, batch):
            m = min(batch, half - start)
            words = np.empty((m, state.n), dtype=bool)
            l0, s0, c0, d0 = source.paths(words, rng)
            l1, s1, c1, d1 = other.paths(words)
            clipped += c0 + c1
            zero += d0 + d1
            # For the equal mixture, each contribution is 2*(x-sqrt(p))^2
            # divided by x^2+p. Scale by the larger weight to avoid underflow.
            z = -0.5 * abs(l0 - l1)
            a = np.exp(z)
            delta = np.where(s0 * s1 < 0, 1 + a, -np.expm1(z))
            losses[k, start : start + m] = 2 * delta**2 / (1 + a**2)
    loss = losses.mean()
    se = np.sqrt(losses.var(axis=1, ddof=1).sum() / half) / 2
    if not np.isfinite(loss + se):
        raise ArithmeticError("nonfinite sampled distance")
    return dict(
        estimate=float(np.sqrt(loss)),
        squared_estimate=float(loss),
        squared_se=float(se),
        lower=float(np.sqrt(max(0.0, loss - 2 * se))),
        upper=float(np.sqrt(loss + 2 * se)),
        samples=int(samples),
        clipped=int(clipped),
        zero_prefixes=int(zero),
    )
