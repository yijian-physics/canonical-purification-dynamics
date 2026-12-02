"""Compact physical-site pump adapter for both onsite and dark-mode gain."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from math import isqrt
from .opening import normalized_gram
from .tensor import distance
from ..coherent_long_time.pump import PumpRoot, basis_rows
from ..coherent_long_time.pump_schmidt import schmidt_mpo
from .source import FactorizedSource
from ..offcritical_siip.pump import source_cores
from ..pump_scaling.kernels import round_root
from ..unified_siip.pump import Adapter as Operations
from .pump_seed import jump_seed


@lru_cache(maxsize=16)
def pump_source(n, gamma):
    return FactorizedSource.from_rails(source_cores(n, gamma))


def projected_source(x, space, gamma):
    return pump_source(x.n, gamma)(x, space)


@lru_cache(maxsize=16)
def opening_rates(n, gamma):
    modes = basis_rows(n, np.arange(n))
    jumps = modes[:-1] + modes[1:]
    return np.sum(jumps * jumps, axis=0) + gamma


def factor_opening(n, gamma, h, cap):
    """Compress the fourth root; the stored and normalized HH† remains positive."""
    if h <= 0 or not np.isfinite(h):
        raise ValueError("opening duration must be finite and positive")
    rates = h * opening_rates(n, gamma)
    empty = np.exp(-rates / 2)
    filled = np.sqrt(-np.expm1(-rates))
    half, info = schmidt_mpo(PumpRoot(np.sqrt(empty), np.sqrt(filled)), isqrt(cap))
    x, norm = normalized_gram(half, cap)
    ideal_norm = np.exp(-np.log(empty + filled).sum())
    eps = info["signed_export_upper"]
    # Factor Frobenius norms are <= 1. Product error is bounded by 2 eps.
    bound = (2 * eps + abs(norm - ideal_norm)) / ideal_norm
    return x, dict(
        method="positive gain-channel HH†",
        compression=bound,
        signed_opening_bound=bound,
        factor_bond=half.bond_dimension(),
        stored_bond=x.bond_dimension(),
        factor_tail=eps,
    )


@dataclass(frozen=True)
class Pump:
    n: int = 8
    gamma: float = 1.0
    radius: int = 6
    state_tol: float = 1e-5
    open_at_work_bond: bool = False

    add = Operations.add
    scale = Operations.scale
    norm = Operations.norm
    distance = staticmethod(distance)
    bond = Operations.bond
    initial = Operations.initial
    positivity = Operations.positivity

    def __post_init__(self):
        if (
            not isinstance(self.n, (int, np.integer))
            or self.n < 2
            or not isinstance(self.radius, (int, np.integer))
            or self.radius < 0
            or self.gamma < 0
            or not np.isfinite(self.gamma)
            or not 0 <= self.state_tol < 1
        ):
            raise ValueError("invalid pump size, gain, or jump-fit radius")

    def open(self, h, cap, work):
        return factor_opening(
            self.n, self.gamma, h, work if self.open_at_work_bond else cap
        )

    def source(self, x, space):
        return projected_source(x, space, self.gamma)

    def seed(self, space, x, prior, b):
        return jump_seed(x, space, self.gamma, self.radius, True)

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        from .force import projected_force

        return projected_force(
            x, work, solver_cfg, self.source, prior=prior, seed=self.seed
        )

    def retract(self, x, cap):
        return round_root(x, cap, self.state_tol)
