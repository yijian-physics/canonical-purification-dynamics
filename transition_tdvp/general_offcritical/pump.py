"""Hermitian physical-site pump force from the projected many-body source."""

from dataclasses import dataclass
from functools import lru_cache
from ..projected import _COORDS
from ..offcritical_siip.pump import source_cores
from .pump_window import local_seed, rotation_seed
import numpy as np
from ..offcritical_siip.pump import projected_rhs
from ..pump_scaling.kernels import (
    make_space,
    round_tangent,
    sylvester_action,
    round_root,
)
from ..unified_siip.pump import Adapter
from ..unified_siip.solver import solve as gmres
from .solver import solve as shared_solve
from .mpo import mpo_force


@lru_cache(maxsize=16)
def pump_generator(n, gamma):
    identity = np.eye(2).ravel()
    return [
        np.einsum("ps,lpiar,a->lsir", _COORDS, w, identity, optimize=True)
        for w in source_cores(n, gamma)
    ]


@dataclass(frozen=True)
class Pump(Adapter):
    gamma: float = 1.0
    support: bool = False
    predictor: bool = False
    method: str = "minres"
    window: bool = False
    rotation: bool = False
    blend: bool = False
    jump_radius: int = -1
    modular_radius: int = -1
    signed_radius: int = -1
    full_window: bool = False
    words: bool = False
    fast_words: bool = False
    audit_stored_force: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.predictor or self.metric != "identity" or self.support:
            raise ValueError(
                "general pump uses the projected source and identity metric"
            )
        if self.method not in ("gmres", "minres", "seed"):
            raise ValueError("unknown projected solver")
        seeds = sum(
            (
                self.window,
                self.rotation,
                self.jump_radius >= 0,
                self.modular_radius >= 0,
                self.signed_radius >= 0,
            )
        )
        if seeds > 1 or (self.method == "seed" or self.blend) and seeds != 1:
            raise ValueError(
                "choose exactly one window option for seed-only or blended modes"
            )
        if (
            (self.words or self.full_window)
            and self.signed_radius < 0
            or self.words
            and self.full_window
        ):
            raise ValueError("choose a signed radius and one modular fitting basis")
        if any(
            r < -1 for r in (self.modular_radius, self.jump_radius, self.signed_radius)
        ):
            raise ValueError("buffer radius must be nonnegative or disabled with -1")
        if self.fast_words and (not self.words or self.signed_radius < 0):
            raise ValueError(
                "fast word fit requires a signed product-word neighborhood"
            )
        if self.gamma <= 0:
            raise ValueError("off-critical pump requires positive onsite gain")

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        if not (
            self.audit_stored_force
            or self.window
            or self.rotation
            or self.jump_radius >= 0
            or self.modular_radius >= 0
            or self.signed_radius >= 0
        ):
            solver = gmres if self.method == "gmres" else shared_solve
            return mpo_force(
                x,
                work,
                solver_cfg,
                lambda root, space: projected_rhs(root, space, self.gamma),
                prior if self.warm else None,
                solver=solver,
            )
        space = make_space(x)
        apply = sylvester_action(space, x)
        source = projected_rhs(x, space, self.gamma)
        seed = space.encode(prior) if self.warm and prior is not None else None
        if self.window:
            seed = local_seed(x, space, pump_generator(x.n, self.gamma))
        if self.rotation:
            seed = rotation_seed(x, space, pump_generator(x.n, self.gamma))
        if self.jump_radius >= 0:
            from .pump_jump_seed import jump_seed

            seed = jump_seed(x, space, self.gamma, self.jump_radius)
        if self.modular_radius >= 0:
            from .pump_modular import modular_seed

            seed = modular_seed(x, space, self.gamma, self.modular_radius)
        if self.signed_radius >= 0:
            from .pump_signed import signed_seed

            if self.fast_words:
                from .word_gram import fast_seed

                seed = fast_seed(x, space, self.gamma, self.signed_radius)
            elif self.words:
                from .pump_signed import word_seed

                seed = word_seed(x, space, self.gamma, self.signed_radius)
            else:
                seed = signed_seed(
                    x, space, self.gamma, self.signed_radius, self.full_window
                )
        if self.blend and prior is not None:
            previous = space.encode(prior)
            difference = seed - previous
            image = apply(difference)
            denom = image @ image
            frac = (
                np.clip(image @ (source - apply(previous)) / denom, 0.0, 1.0)
                if denom
                else 0.0
            )
            seed = previous + frac * difference
        solve = gmres if self.method == "gmres" else shared_solve
        if self.method == "seed":
            if seed is None:
                raise ValueError("seed-only needs a window seed")
            v = seed
            res = np.linalg.norm(apply(v) - source) / max(
                np.linalg.norm(source), 1e-300
            )
            info = dict(
                matvecs=1,
                iterations=0,
                relative_residual=res,
                converged=bool(res <= solver_cfg.rtol),
                solver="seed",
            )
        else:
            v, info = solve(apply, source, initial=seed, config=solver_cfg)
        if self.blend and prior is not None:
            info["matvecs"] += 2
            info["blend_fraction"] = float(frac)
        radial = space.encode(x)
        force, cut = round_tangent(
            space, v - (radial @ v) * radial, work, return_info=True
        )
        info.update(cut, dimension=space.dimension, force_bond=force.bond_dimension())
        if self.audit_stored_force:
            from ..projected import _LEFT, _transform
            from galerkin_sylvester_tdvp.witness_anchor_preconditioner import (
                encode_action,
            )

            left = [np.einsum("asb,ist->aitb", a, _LEFT) for a in x.tensors]
            image = (
                2
                * encode_action(
                    space.frame, left, _transform(force, _COORDS.conj())
                ).real
            )
            info["stored_relative_residual"] = float(
                np.linalg.norm(image - source) / max(np.linalg.norm(source), 1e-300)
            )
            info["audit_matvecs"] = 1
        return force, info

    def retract(self, x, cap):
        return round_root(x, cap)
