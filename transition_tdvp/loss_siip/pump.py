"""Physical MPO S-II-P for continuations of the pump. No force guess from modes."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from galerkin_sylvester_tdvp.tangent_frame import TangentFrame
from ..compact_siip.pump import Pump as Base, pump_source
from ..compact_siip.pump_study import signed_opening
from ..compact_siip.source import squared_tile
from ..general_offcritical.solver import solve
from ..pump_scaling.kernels import Space, _pauli, round_tangent, sylvester_action


class OneSpace(Space):
    def __init__(self, x):
        g, real = _pauli(x)
        if not real:
            raise ValueError("Expected an MPO in real Hermitian gauge")
        self.frame = TangentFrame(g, "one")
        self.dimension = self.frame.dimension
        self.support = "none"


def one_source(x, space, w):
    """Project L(X²) on the one-site tangent for general Liouvillian rails."""
    frame = space.frame
    if frame.width != 1 or frame.n != x.n or len(w) != x.n:
        raise ValueError("expected matching lengths and a one-site frame")
    suffix = np.ones((1, 1, 1, 1))
    right = [None] * x.n
    for j in reversed(range(x.n)):
        right[j] = suffix.reshape(suffix.shape[0], -1).T
        if j:
            a = x.tensors[j].transpose(2, 1, 0)
            tile = squared_tile(suffix, a, w[j].transpose(3, 1, 2, 0))
            suffix = np.tensordot(
                frame.right.tensors[j].conj(), tile, axes=((1, 2), (1, 0))
            )
    prefix = np.ones((1, 1, 1, 1))
    coords = np.empty(frame.dimension, complex)
    for j, (basis, rhs) in enumerate(zip(frame.complements, right)):
        tile = squared_tile(prefix, x.tensors[j], w[j])
        left = tile.reshape(4 * prefix.shape[0], -1)
        coords[frame.offsets[j]:frame.offsets[j+1]] = (
            basis.conj().T @ (left @ rhs)
        ).ravel()
        if j < x.n - 1:
            prev = frame.left.tensors[j].reshape(left.shape[0], -1)
            prefix = (prev.conj().T @ left).reshape(prev.shape[1], *tile.shape[2:])
    return space.restrict(coords)


@dataclass(frozen=True)
class Pump(Base):
    gamma: float = 0.0
    width: int = 1
    start: float = 4.
    cap: int = 24

    def __post_init__(self):
        super().__post_init__()
        if self.width not in (1, 2) or not 0 < self.start < np.inf or self.cap < 1:
            raise ValueError("expected a one- or two-site positive-time continuation")

    def initial(self):
        return signed_opening(self.n, self.gamma, self.start, self.cap, self.state_tol)[0]

    def seed(self, space, x, prior, b):
        return None if prior is None else space.encode(prior)

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        if self.width == 2:
            return super().force(x, t, cap, work, solver_cfg, prior)
        tick = perf_counter()
        space = OneSpace(x)
        b = one_source(x, space, pump_source(x.n, self.gamma).cores)
        apply = sylvester_action(space, x)
        build = perf_counter() - tick
        tick = perf_counter()
        initial = self.seed(space, x, prior, b)
        seed_time = perf_counter() - tick
        tick = perf_counter()
        v, receipt = solve(apply, b, initial=initial, config=solver_cfg)
        solve_time = perf_counter() - tick
        tick = perf_counter()
        radial = space.encode(x)
        v -= (radial @ v) * radial
        f, cut = round_tangent(space, v, work, return_info=True)
        receipt.update(
            cut, action="one", dimension=space.dimension,
            force_bond=f.bond_dimension(), round_seconds=perf_counter()-tick,
            build_seconds=build, seed_seconds=seed_time, solve_seconds=solve_time,
        )
        return f, receipt
