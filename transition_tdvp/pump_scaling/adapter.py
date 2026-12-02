"""Current-root pump force with optional bounded projected corrections."""

from dataclasses import dataclass, field
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from ..unified_siip.pump import Adapter as Original
from ..unified_siip.solver import solve
from ..offcritical_siip import pump as physical
from ..projected import _COORDS, _LEFT, _transform
from ..spcg_galerkin_scaling.charge_frame import make_space as original_space
from ..vacuum_spatial_tdvp.pump_spatial import pair_ops, retract_support
from cp_accuracy_refinement import hermitian_round
from .numerics import Correction, refine


@dataclass(frozen=True)
class Adapter(Original):
    mode: str = "range"
    correction: Correction = field(default_factory=Correction)
    fast: bool = True
    audit_force: bool = False
    real_action: bool = True
    skip_unused_source: bool = True
    direct_round: bool = True
    state_tol: float = 0.0
    force_tol: float = 0.0
    predictor_kind: str = "legacy"

    def __post_init__(self):
        super().__post_init__()
        if self.mode not in ("range", "gmres"):
            raise ValueError("unknown projected correction")
        if self.predictor_kind not in ("legacy", "gaussian", "measured", "hybrid"):
            raise ValueError("unknown current-root force predictor")
        if self.metric != "identity":
            raise ValueError("this pump route uses an identity metric")
        if (
            not self.predictor
            and self.mode == "range"
            and self.correction.iterations == 0
        ):
            raise ValueError(
                "zero-correction evolution requires a current-root predictor"
            )
        if (
            not np.isfinite([self.state_tol, self.force_tol]).all()
            or min(self.state_tol, self.force_tol) < 0
            or max(self.state_tol, self.force_tol) >= 1
        ):
            raise ValueError("relative truncation budgets must lie in [0, 1)")
        if not self.fast and (self.state_tol or self.force_tol):
            raise ValueError("truncation budgets require fast rounding")
        if not self.direct_round and self.force_tol:
            raise ValueError("force_tol requires direct tangent rounding")

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        if self.fast:
            from .kernels import make_space, round_force
        else:
            make_space = original_space
            round_force = lambda x, cap: hermitian_round(x, cap)
        timings = {}
        tick = perf_counter()
        space = make_space(x)
        frame = space.frame
        timings["frame_seconds"] = perf_counter() - tick
        tick = perf_counter()
        predictor_only = self.mode == "range" and self.correction.iterations == 0
        evaluate_source = (
            not predictor_only or self.audit_force or not self.skip_unused_source
        )
        left = (
            [np.einsum("asb,ist->aitb", a, _LEFT) for a in x.tensors]
            if evaluate_source
            else None
        )
        b = physical.projected_rhs(x, space, self.gamma) if evaluate_source else None
        timings["source_seconds"] = perf_counter() - tick
        tick = perf_counter()

        def action(v):
            return 2 * encode_action(frame, left, frame.decode(v)).real

        if evaluate_source and self.fast and self.real_action:
            from .kernels import sylvester_action

            action = sylvester_action(space, x)
        start = np.zeros(space.dimension)
        predictor_info = {}
        if self.predictor:
            if self.predictor_kind == "legacy":
                coefficient = physical.current_coefficient(x, self.gamma)
            elif self.predictor_kind == "hybrid":
                from .numerics import coefficient_hybrid

                coefficient, predictor_info = coefficient_hybrid(x, self.gamma)
            else:
                from .numerics import coefficient_gaussian

                coefficient, predictor_info = coefficient_gaussian(
                    x, self.gamma, measured=self.predictor_kind == "measured"
                )
            rails = [
                np.einsum("ps,lsir->lpir", _COORDS.conj(), o, optimize=True)
                for o in pair_ops(self.n, coefficient)
            ]
            start = encode_action(frame, rails, x).real
            predictor_info["predictor_operator_bond"] = max(o.shape[-1] for o in rails)
        elif self.warm and prior is not None:
            start = space.encode(prior)
        timings["predictor_seconds"] = perf_counter() - tick
        tick = perf_counter()
        if predictor_only and not evaluate_source:
            v = start
            info = dict(iterations=0, matvecs=0, converged=None, source_evaluated=False)
        elif self.mode == "range":
            v, info = refine(action, b, start, self.correction)
        else:
            v, info = solve(action, b, initial=start, config=solver_cfg)
        timings["solve_seconds"] = perf_counter() - tick
        tick = perf_counter()
        radial = space.encode(x)
        velocity = v - (v @ radial) * radial
        if self.fast and self.direct_round:
            from .kernels import round_tangent

            force, cutinfo = round_tangent(
                space, velocity, work, relative_tol=self.force_tol, return_info=True
            )
            info.update(cutinfo)
        else:
            force = round_force(space.decode(velocity), work)
        timings["force_round_seconds"] = perf_counter() - tick
        tick = perf_counter()
        if self.audit_force:
            image = (
                2 * encode_action(frame, left, _transform(force, _COORDS.conj())).real
            )
            info.update(
                stored_relative=float(
                    np.linalg.norm(image - b) / max(np.linalg.norm(b), 1e-300)
                )
            )
        timings["force_audit_seconds"] = perf_counter() - tick
        info.update(timings)
        info.update(
            predictor_info, dimension=space.dimension, force_bond=force.bond_dimension()
        )
        return force, info

    def retract(self, x, cap):
        if not self.fast:
            return super().retract(x, cap)
        from .kernels import round_root

        y, cut = round_root(x, cap, relative_tol=self.state_tol)
        if self.support and self.gamma == 0:
            projected = retract_support(y, cap)
            # The second rounding/support operation is an actual additional
            # displacement, not a surrogate for the first discarded weight.
            cut += tn.distance(y, projected)
            y = projected
        return y, float(cut)
