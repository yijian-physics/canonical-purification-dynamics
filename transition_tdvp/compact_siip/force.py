"""One projected Sylvester force implementation for physical qubit roots."""

from time import perf_counter

from .source import FactorizedSource
from .tensor import distance
from .real_action import RealAction
from ..general_offcritical.solver import solve
from ..general_offcritical.mpo import MPOModel as GeneralModel
from ..pump_scaling.kernels import make_space, round_tangent


def projected_force(
    x, work, solver_cfg, source, prior=None, seed=None, *, prepare=None
):
    """Solve B*{X,Bv}=B*L(X²), remove the radial component and round once."""
    tick = perf_counter()
    space = make_space(x)
    b = source(x, space)
    apply = (prepare or RealAction)(space, x)
    build = perf_counter() - tick
    tick = perf_counter()
    if seed is None:
        initial = space.encode(prior) if prior is not None else None
    else:
        initial = seed(space, x, prior, b)
    seed_time = perf_counter() - tick
    tick = perf_counter()
    v, receipt = solve(apply, b, initial=initial, config=solver_cfg)
    solve_time = perf_counter() - tick
    tick = perf_counter()
    radial = space.encode(x)
    v -= (radial @ v) * radial
    if isinstance(apply, RealAction):
        f, cut = apply.finish(v, work)
    else:
        f, cut = round_tangent(space, v, work, return_info=True)
    round_seconds = perf_counter() - tick
    receipt.update(
        cut,
        action=type(apply).__name__,
        round_seconds=round_seconds,
        dimension=space.dimension,
        force_bond=f.bond_dimension(),
        build_seconds=build,
        seed_seconds=seed_time,
        solve_seconds=solve_time,
    )
    return f, receipt


class MPOModel(GeneralModel):
    """Supply a physical Liouvillian MPO, an initial root and optionally a force seed."""

    distance = staticmethod(distance)

    def __init__(self, initial_root, generator, opening=None, seed=None):
        self.source = FactorizedSource(generator)
        self.n = initial_root.n
        if self.n != len(self.source.cores):
            raise ValueError("generator and root lengths differ")
        norm = self.norm(initial_root)
        if not 0 < norm < float("inf"):
            raise ValueError("initial Hermitian root must have finite positive norm")
        self.root, self.opening, self.seed = (
            self.scale(initial_root, 1 / norm),
            opening,
            seed,
        )

    def open(self, t, cap, work):
        if self.opening is None:
            raise ValueError(
                "provide a physical opening for rank-deficient initial data"
            )
        root, info = self.opening(t, cap, work)
        if root.n != self.n or root.bond_dimension() > work:
            raise ValueError("opening must preserve length and fit the work bond")
        norm = self.norm(root)
        if not 0 < norm < float("inf"):
            raise ArithmeticError("zero or nonfinite physical opening")
        return self.scale(root, 1 / norm), info

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        return projected_force(x, work, solver_cfg, self.source, prior, self.seed)
