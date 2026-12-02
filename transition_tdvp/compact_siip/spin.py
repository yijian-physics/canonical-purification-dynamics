"""Physical S120 root evolution with the compact projected Sylvester solver."""

from dataclasses import dataclass

from ..general_offcritical.spin import generator_cores
from ..offcritical_siip.spin import local_channel
from ..pump_scaling.kernels import round_root
from ..unified_siip.spin import Adapter as Operations
from .force import projected_force
from .source import FactorizedSource
from .spin_open import conditional_gram, positive_shift
from .tensor import distance


@dataclass
class Adapter:
    n: int = 8
    gamma: float = 1.0
    window: int = 6
    root_cut: float = 1.5e-4
    positive_opening: bool = True

    initial = Operations.initial
    linear = Operations.linear
    propagate = Operations.propagate
    add = Operations.add
    scale = Operations.scale
    norm = Operations.norm
    distance = staticmethod(distance)
    bond = Operations.bond
    positivity = Operations.positivity

    def __post_init__(self):
        Operations.__post_init__(self)
        if self.window < 2 or not 0 <= self.root_cut < 1:
            raise ValueError("expected an opening window >= 2 and a valid per-root cut")

        self.source = FactorizedSource(generator_cores(self.n, self.gamma))

    def open(self, t, cap, work):
        # The opening may borrow two existing work bonds for the Gram cut.
        # Reserve one final bond for the identity lift before returning to chi.
        if self.positive_opening and work == 1:
            return conditional_gram(
                self.n,
                lambda width: local_channel(width, t, self.gamma),
                self.window,
                1,
                1,
                strict=True,
            )
        gram_cap = min(cap + 2, work - 1) if self.positive_opening else cap
        return self.window_open(t, cap, gram_cap, self.positive_opening)

    def window_open(self, t, factor_cap, gram_cap, positive):
        x, info = conditional_gram(
            self.n,
            lambda width: local_channel(width, t, self.gamma),
            self.window,
            factor_cap,
            gram_cap,
        )
        if positive:
            cut = info["compression"]
            x, lift = positive_shift(x, cut)
            info.update(
                shift=cut,
                gram_cut=cut,
                lift=lift,
                compression=cut + lift,
                negative_upper=0.0,
                strict=True,
                bond=x.bond_dimension(),
                opening_cut_cap=gram_cap,
            )
        return x, info

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        return projected_force(x, work, solver_cfg, self.source, prior=prior)

    def retract(self, x, cap):
        return round_root(x, cap, relative_tol=self.root_cut)
