"""Physical-site S-II-P for a qubit Liouvillian supplied as an MPO."""

from time import perf_counter
import numpy as np
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from ..projected import _COORDS
from ..pump_scaling.kernels import (
    make_space,
    round_root,
    round_tangent,
    sylvester_action,
)
from ..unified_siip.pump import Adapter as RootOperations
from .solver import solve


class GeneratorSource:
    """Fuse a row-major Liouvillian MPO with left multiplication by the root.

    The local tensor has indices (left, output_row_col, input_row_col, right).
    The two occurrences of X in L(X²) are contracted directly with the frame.
    """

    def __init__(self, cores):
        left = np.array([np.kron(e.reshape(2, 2), np.eye(2)) for e in np.eye(4)])
        self.rails = []
        bond = 1
        for w in cores:
            w = np.asarray(w)
            if w.ndim != 4 or w.shape[:3] != (bond, 4, 4) or not np.isfinite(w).all():
                raise ValueError("invalid qubit Liouvillian MPO")
            self.rails.append(
                np.einsum("ps,lsmr,ami->lpiar", _COORDS.conj(), w, left, optimize=True)
            )
            bond = w.shape[-1]
        if len(self.rails) < 2 or bond != 1:
            raise ValueError("expected an open qubit chain of length at least two")

    def __call__(self, x, space):
        if x.n != len(self.rails):
            raise ValueError("generator and root lengths differ")
        operators = []
        for a, w in zip(x.tensors, self.rails):
            o = np.einsum("lpiar,uaq->lupirq", w, a, optimize=True)
            operators.append(
                o.reshape(w.shape[0] * a.shape[0], 4, 4, w.shape[-1] * a.shape[-1])
            )
        return space.restrict(encode_action(space.frame, operators, x))


def mpo_force(x, work, solver_cfg, source, prior=None, solver=solve, seed_fn=None):
    tick = perf_counter()
    space = make_space(x)
    b = source(x, space)
    apply = sylvester_action(space, x)
    build_seconds = perf_counter() - tick
    tick = perf_counter()
    if seed_fn is None:
        initial = space.encode(prior) if prior is not None else None
    else:
        initial = seed_fn(space, x, prior, b)
    seed_seconds = perf_counter() - tick
    tick = perf_counter()
    v, info = solver(apply, b, initial=initial, config=solver_cfg)
    solve_seconds = perf_counter() - tick
    radial = space.encode(x)
    f, cut = round_tangent(space, v - (radial @ v) * radial, work, return_info=True)
    info.update(cut)
    info.update(
        dimension=space.dimension,
        force_bond=f.bond_dimension(),
        source_bond=0,  # No separately materialized source MPO.
        build_seconds=build_seconds,
        seed_seconds=seed_seconds,
        solve_seconds=solve_seconds,
    )
    if isinstance(source, GeneratorSource):
        info["source_rail_bond"] = max(
            w.shape[-1] * a.shape[-1] for w, a in zip(source.rails, x.tensors)
        )
    return f, info


class MPOModel:
    """Full-rank initial root, or a physical positive opening supplied by the caller."""

    add = RootOperations.add
    norm = RootOperations.norm
    bond = RootOperations.bond
    scale = RootOperations.scale
    distance = RootOperations.distance
    positivity = RootOperations.positivity

    def __init__(self, initial_root, generator, opening=None, seed=None):
        self.n = initial_root.n
        self.source = GeneratorSource(generator)
        if len(self.source.rails) != self.n:
            raise ValueError("generator and root lengths differ")
        self.root = initial_root
        self.opening = opening
        self.seed = seed

    def initial(self):
        return self.root

    def open(self, t, cap, work):
        if self.opening is None:
            raise ValueError(
                "supply a positive opening for rank-deficient initial data, or set opening=0 for full support"
            )
        root, receipt = self.opening(t, cap, work)
        if root.n != self.n:
            raise ValueError("opening changed the chain length")
        root, cut = self.retract(root, cap)
        # The supplied opening and the final cap can incur distinct truncations.
        info = dict(receipt)
        info["compression"] = float(info.get("compression", 0.0)) + cut
        return root, info

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        return mpo_force(x, work, solver_cfg, self.source, prior, seed_fn=self.seed)

    def retract(self, x, cap):
        return round_root(x, cap)
