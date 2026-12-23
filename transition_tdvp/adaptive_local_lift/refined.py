"""Second freeze. A conservative fallback on impure local inputs."""

from dataclasses import dataclass, replace
from time import perf_counter
import numpy as np
from . import solver as v1


@dataclass(frozen=True)
class Policy(v1.Policy):
    impurity: float = 0.03


class Adaptive(v1.Adaptive):
    def update(self, j, d, channel):
        p = self.p
        if p.fixed or d > min(self.n - 1, p.w):
            return super().update(j, d, channel)
        stamp = perf_counter()
        self.y.move_center(j)
        rho = v1.marginal(v1.block(self.y, j, d), d)
        impurity = 1.0 - float(np.vdot(rho, rho).real)
        # When separate fit halos are available, avoid shrinking on mixed inputs.
        wide = impurity > p.impurity and min(self.n - 1, p.r) >= p.w + 2
        if wide:
            self.p = replace(p, fixed=True)
        self.clock["marginal_s"] += perf_counter() - stamp
        try:
            result = super().update(j, d, channel)
        finally:
            self.p = p
        self.history[-1].update(impurity=impurity, wide=wide)
        if wide:
            self.history[-1]["queries"][0]["reason"] = "mixed support"
        return result
