"""Physical creation-pump adapter for the common S-II-P solver and time driver."""

from dataclasses import dataclass
import numpy as np
from factor_tdvp.tangent_solver import tn, mpo
from cp_accuracy_refinement import hermitian_round
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action
from ..offcritical_siip import pump as physical
from ..projected import _COORDS, _LEFT, _transform
from ..spcg_galerkin_scaling.charge_frame import make_space
from ..vacuum_spatial_tdvp.pump_spatial import pair_ops, retract_support


@dataclass(frozen=True)
class Adapter:
    n: int = 4
    gamma: float = 0.0
    predictor: bool = True
    warm: bool = True
    metric: str = "identity"
    support: bool = True

    def __post_init__(self):
        if self.n < 2 or not np.isfinite(self.gamma) or self.gamma < 0:
            raise ValueError("invalid physical size or onsite gain")
        if self.metric not in ("identity", "product"):
            raise ValueError("unknown projected metric")

    def initial(self):
        return tn.vacuum(self.n)

    def open(self, t, cap, work):
        cfg = physical.Config(
            n=self.n,
            gamma=self.gamma,
            cap=cap,
            work=work,
            dark=self.support and self.gamma == 0,
        )
        x, receipt = physical.prepare(cfg, t)
        receipt["compression"] = receipt["signed_opening_bound"]
        return x, receipt

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        from .solver import solve

        space = make_space(x)
        frame = space.frame
        left = [np.einsum("asb,ist->aitb", a, _LEFT) for a in x.tensors]
        b = physical.projected_rhs(x, space, self.gamma)

        def action(v):
            return 2 * encode_action(frame, left, frame.decode(v)).real

        start = None
        if self.predictor:
            rails = [
                np.einsum("ps,lsir->lpir", _COORDS.conj(), o, optimize=True)
                for o in pair_ops(self.n, physical.current_coefficient(x, self.gamma))
            ]
            start = encode_action(frame, rails, x).real
        elif self.warm and prior is not None:
            start = space.encode(prior)
        precondition = None
        if self.metric == "product":
            weights = mpo.product_preconditioner(x)
            ops = [
                (_COORDS.conj() @ np.kron(w, w.T) @ _COORDS.T).reshape(1, 4, 4, 1)
                for w in weights
            ]
            precondition = lambda v: encode_action(frame, ops, frame.decode(v)).real
        v, info = solve(
            action, b, initial=start, precondition=precondition, config=solver_cfg
        )
        radial = space.encode(x)
        force = hermitian_round(space.decode(v - np.dot(v, radial) * radial), work)
        image = 2 * encode_action(frame, left, _transform(force, _COORDS.conj())).real
        info.update(
            dimension=space.dimension,
            source_norm=float(np.linalg.norm(b)),
            projected_residual=float(np.linalg.norm(image - b)),
            projected_relative=float(
                np.linalg.norm(image - b) / max(np.linalg.norm(b), 1e-300)
            ),
            force_bond=force.bond_dimension(),
        )
        return force, info

    def add(self, x, y, c=1.0):
        return tn.add(x, y, beta=c)

    def scale(self, x, c):
        return tn.scale(x, c)

    def norm(self, x):
        return tn.norm(x)

    def distance(self, x, y):
        return tn.distance(x, y)

    def retract(self, x, cap):
        length = tn.norm(x)
        if not np.isfinite(length) or length == 0:
            raise ArithmeticError("empty or nonfinite root")
        normalized = tn.scale(x, 1 / length)
        y = hermitian_round(normalized, cap, normalize=True)
        if self.support and self.gamma == 0:
            y = retract_support(y, cap)
        return y, tn.distance(normalized, y)

    def bond(self, x):
        return x.bond_dimension()

    def positivity(self, x):
        """Necessary local positivity checks from normalized partial traces of X.

        Negative local spectra give a lower bound on the global negative norm.
        Passing this inexpensive check never proves global positivity.
        """
        tr = [(a[:, 0, :] + a[:, 3, :]) / np.sqrt(2.0) for a in x.tensors]
        left = [np.ones(1)]
        for a in tr:
            left.append(left[-1] @ a)
        right = [None] * (self.n + 1)
        right[-1] = np.ones(1)
        for j in reversed(range(self.n)):
            right[j] = tr[j] @ right[j + 1]
        negative = 0.0
        for j in sorted({0, max(0, (self.n - 2) // 2), self.n - 2}):
            pair = np.einsum(
                "a,asb,buc,c->su", left[j], x.tensors[j], x.tensors[j + 1], right[j + 2]
            )
            matrix = pair.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
            vals = np.linalg.eigvalsh((matrix + matrix.conj().T) / 2)
            negative = max(negative, float(np.linalg.norm(np.minimum(vals, 0))))
        return dict(
            negative=negative,
            checked=3 if self.n > 3 else self.n - 1,
            normalized_trace=float(np.real(left[-1][0])),
        )
