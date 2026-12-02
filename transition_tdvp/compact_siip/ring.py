"""Parity-preserving S-II-P for the diagonal SWSSB ring."""

from functools import lru_cache
from time import perf_counter

import numpy as np

from ..general_offcritical.ring import Adapter as Previous
from ..general_offcritical.solver import solve
from ..root_only_certified import ring_tt as tt
from ..root_only_certified.ring_solver import Frame
from ..scalable_siip.ring_channel import SYMBOL, generator, relative_root
from ..scalable_siip.ring_fused import project, symmetric_square
from .ring_action import ChargeAction


@lru_cache(maxsize=8)
def compact_generator(n, alpha):
    g = generator(n, alpha)
    # Remove linearly dependent periodic-event paths once at roundoff.
    return tt.rounded(g, g.bond, charges=SYMBOL)[0]


class Adapter(Previous):
    round = staticmethod(tt.rounded)

    def __init__(self, n=6, alpha=0.44, *, cached=True, compress_generator=True):
        super().__init__(n, alpha)
        self.cached = cached
        self.compress_generator = compress_generator

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        start = perf_counter()
        frame = Frame(x)
        scaled = relative_root(x)
        square = symmetric_square(x)
        density, loss = self.round(square, work)
        op = (compact_generator if self.compress_generator else generator)(
            x.n, self.alpha
        )
        b = project(frame, op, density)
        apply = (
            ChargeAction(frame, scaled)
            if self.cached and x.bond >= 10
            else lambda v: 2 * frame.encode(frame.decode(v), scaled.a)
        )
        build_seconds = perf_counter() - start
        tick = perf_counter()
        seed = frame.encode(prior) if prior is not None else None
        seed_seconds = perf_counter() - tick
        tick = perf_counter()
        v, info = solve(apply, b, initial=seed, config=solver_cfg)
        solve_seconds = perf_counter() - tick
        radial = frame.encode(x)
        force, cut = self.round(frame.decode(v - (radial @ v) * radial), work)
        return force, dict(
            info,
            dimension=frame.dimension,
            force_cut=cut,
            source_radius=float(
                x.n * (1 + self.alpha + (1 - self.alpha) * np.sqrt(2)) * loss
            ),
            peak_bond=max(square.bond, op.bond, force.bond),
            square_bond=square.bond,
            source_bond=density.bond,
            generator_bond=op.bond,
            force_bond=force.bond,
            build_seconds=build_seconds,
            solve_seconds=solve_seconds,
            seed_seconds=seed_seconds,
            force_seconds=perf_counter() - start,
        )
