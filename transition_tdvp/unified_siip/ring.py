"""Physical odd-ring adapter for the common adaptive project-first solver."""

from functools import lru_cache
import numpy as np
from ..root_only_certified import ring_tt as tt
from ..root_only_certified.ring_solver import Frame
from ..scalable_siip.ring_channel import relative_root
from ..scalable_siip.ring_fused import rhs
from .solver import solve


@lru_cache(maxsize=32)
def probes(n):
    """Deterministic physical odd words, with single defects at every site."""
    rng = np.random.default_rng(103149 + n)
    words = rng.integers(0, 2, size=(32, n))
    words[:, -1] ^= (words.sum(axis=1) + 1) % 2
    return np.vstack((np.eye(n, dtype=int), words))


class Adapter:
    name = "ring"

    def __init__(self, n=6, alpha=0.44, metric="product", warm=True):
        if n < 3 or not 0 <= alpha <= 1 or metric not in ("identity", "product"):
            raise ValueError("invalid ring or metric")
        self.n, self.alpha, self.metric, self.warm = n, alpha, metric, warm
        tt.FAST_REDUCE.set(True)

    def initial(self):
        return tt.uniform(self.n)

    def open(self, t, cap, work):
        return self.initial(), dict(kind="initial")

    @staticmethod
    def add(x, y, c=1.0):
        return tt.add(x, y, c)

    @staticmethod
    def scale(x, c):
        return tt.scale(x, c)

    @staticmethod
    def norm(x):
        return tt.stable_norm(x)

    @staticmethod
    def distance(x, y):
        return tt.stable_norm(tt.add(x, y, -1.0))

    @staticmethod
    def bond(x):
        return x.bond

    @staticmethod
    def retract(x, cap):
        norm = tt.stable_norm(x)
        if not norm > 0 or not np.isfinite(norm):
            raise ArithmeticError("invalid root norm")
        y, cut = tt.rounded(x, cap, normalize=True)
        # Orthogonal TT-SVD's discarded norm also includes the final normalization.
        retained = max(0.0, 1 - (cut / norm) ** 2)
        return y, float(np.hypot(cut / norm, 1 - np.sqrt(retained)))

    def force(self, x, t, cap, work, solver_cfg, prior):
        frame = Frame(x)
        scaled = relative_root(x)
        b, source_radius, peak = rhs(frame, x, self.alpha, work)

        def apply(v):
            return 2 * frame.encode(frame.decode(v), scaled.a)

        pre = None
        if self.metric == "product":
            weights = [a.reshape(1, 2, 1) for a in tt.weights(x)]
            pre = lambda v: frame.encode(frame.decode(v), weights)
        seed = frame.encode(prior) if self.warm and prior is not None else None
        v, info = solve(apply, b, initial=seed, precondition=pre, config=solver_cfg)
        radial = frame.encode(x)
        force, cut = tt.rounded(frame.decode(v - (radial @ v) * radial), work)
        info = dict(
            info,
            dimension=frame.dimension,
            source_radius=source_radius,
            force_cut=cut,
            peak_bond=max(peak, force.bond),
            stored_residual=float(
                np.linalg.norm(b - 2 * frame.encode(force, scaled.a))
            ),
        )
        return force, info

    def positivity(self, x):
        words = probes(x.n)
        amplitudes = np.ones((len(words), 1))
        for j, a in enumerate(x.a):
            amplitudes = np.einsum(
                "bi,bij->bj", amplitudes, a[:, words[:, j], :].transpose(1, 0, 2)
            )
        # Distinct computational words are orthogonal, so negative amplitudes
        # give a lower bound on the Frobenius negative part.
        unique = np.unique(words, axis=0, return_index=True)[1]
        negative = max(
            float(np.linalg.norm(np.minimum(amplitudes[unique, 0], 0.0))),
            -tt.dot(x, tt.uniform(self.n)),
        )
        return dict(
            negative=negative, checked=len(unique), kind="physical amplitude probes"
        )
