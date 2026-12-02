"""Physical S120 adapter using the shared unpreconditioned Sylvester solve."""

from dataclasses import dataclass
from functools import lru_cache, partial

import numpy as np

from ..coherent_long_time.tdvp import DIFFERENCE
from .pump_window import local_seed

from ..pump_scaling.kernels import round_root
from ..unified_siip.spin import Adapter as PhysicalSpin, projected_source
from .mpo import mpo_force


@lru_cache(maxsize=12)
def generator_cores(n, gamma):
    """Three rails for the S120 generator in the common jump basis."""
    w = np.zeros((3, 4, 3))
    w[0, :, 0] = w[2, :, 2] = 1.0
    w[0, :, 1] = DIFFERENCE
    w[1, :, 2] = -DIFFERENCE
    w[0, :, 2] = -(1.0 + 0.5 * gamma) * DIFFERENCE**2
    full = np.einsum("lpr,pq->lpqr", w, np.eye(4))
    return [full[:1], *([full] * (n - 2)), full[:, :, :, 2:]]


@dataclass
class Adapter(PhysicalSpin):
    gamma: float = 1.0
    metric: str = "identity"
    marginal_seed: bool = False

    def __post_init__(self):
        super().__post_init__()
        if (
            self.metric != "identity"
            or self.excitation_until
            or self.source != "direct"
            or not self.fast_round
        ):
            raise ValueError(
                "shared spin route uses the direct source, real rounding and an identity metric"
            )

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        def seed(space, root, previous, source):
            return local_seed(root, space, generator_cores(root.n, self.gamma))

        return mpo_force(
            x,
            work,
            solver_cfg,
            partial(projected_source, gamma=self.gamma),
            prior if self.warm else None,
            seed_fn=seed if self.marginal_seed else None,
        )

    def retract(self, x, cap):
        return round_root(x, cap)
