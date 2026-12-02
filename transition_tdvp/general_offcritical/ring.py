"""Projected Sylvester evolution of a diagonal root in the odd ring sector."""

import numpy as np
from ..root_only_certified import ring_tt as tt
from ..root_only_certified.ring_solver import Frame
from ..scalable_siip.ring_channel import relative_root
from ..scalable_siip.ring_fused import rhs
from ..unified_siip.ring import Adapter as Ring
from .solver import solve


class Adapter(Ring):
    def __init__(self, n=6, alpha=0.3):
        super().__init__(n, alpha, metric="identity", warm=True)

    @staticmethod
    def retract(x, cap):
        # Right-to-left QR and left-to-right TT-SVD already orthogonalize the
        # root. Its last core contains the entire norm after truncation.
        rounded, cut = tt.rounded(x, cap)
        retained = np.linalg.norm(rounded.a[-1])
        if retained <= 0 or not np.isfinite(retained):
            raise ArithmeticError("invalid root norm")
        total = np.hypot(retained, cut)
        discarded_fraction = cut / total
        displacement = discarded_fraction * np.sqrt(2 / (1 + retained / total))
        return tt.scale(rounded, 1 / retained), float(displacement)

    def force(self, x, t, cap, work, solver_cfg, prior):
        frame = Frame(x)
        scaled = relative_root(x)
        b, radius, peak = rhs(frame, x, self.alpha, work)
        seed = frame.encode(prior) if prior is not None else None

        def apply(v):
            return 2 * frame.encode(frame.decode(v), scaled.a)

        coords, info = solve(apply, b, initial=seed, config=solver_cfg)
        radial = frame.encode(x)
        force, loss = tt.rounded(
            frame.decode(coords - (coords @ radial) * radial), work
        )
        return force, dict(
            info,
            source_radius=radius,
            force_cut=loss,
            peak_bond=max(peak, force.bond),
            dimension=frame.dimension,
        )
