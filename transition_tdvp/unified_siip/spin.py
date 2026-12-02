"""S120 adapter for the common adaptive project-first root integrator."""

from dataclasses import dataclass

import numpy as np
from cp_accuracy_refinement import hermitian_round

from factor_tdvp.tangent_solver import tn
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action

from ..coherent_long_time import tdvp
from ..offcritical_siip import spin as physical
from ..offcritical_siip.spin_score import reduced
from ..projected import _PAULI
from ..scalable_siip.spin import metric
from ..scalable_siip.spin_predict import excitation_prior
from ..spcg_galerkin_scaling.projected_solver import Problem
from .solver import solve


def projected_source(x, space, gamma):
    """Contract B* L(X²) with generator rails and one X in each operand.

    No square or source MPO is built and no intermediate truncation is used.
    The operator bond is 3 chi, rather than the source's 3 chi squared.
    """
    w = np.zeros((3, 4, 3))
    w[0, :, 0] = w[2, :, 2] = 1.0
    w[0, :, 1] = tdvp.DIFFERENCE
    w[1, :, 2] = -tdvp.DIFFERENCE
    w[0, :, 2] = -(1.0 + 0.5 * gamma) * tdvp.DIFFERENCE**2
    ops = []
    for j, a in enumerate(x.tensors):
        g = w[:1] if j == 0 else w[:, :, 2:] if j == x.n - 1 else w
        left, _, right = a.shape
        gl, _, gr = g.shape
        op = np.einsum(
            "aikb,lijr,pij->lapkjrb",
            a.reshape(left, 2, 2, right),
            g.reshape(gl, 2, 2, gr),
            _PAULI.conj(),
            optimize=True,
        )
        ops.append(op.reshape(gl * left, 4, 4, gr * right))
    return space.restrict(encode_action(space.frame, ops, x).real)


@dataclass
class Adapter:
    n: int = 4
    gamma: float = 0.0
    metric: str = "counter"
    window: int = 3
    single: bool = True
    warm: bool = True
    excitation_until: float = 0.0
    lawson: bool = True
    source: str = "direct"
    fast_round: bool = True
    name: str = "spin"

    def __post_init__(self):
        if self.n < 2 or self.gamma < 0 or not np.isfinite(self.gamma):
            raise ValueError("invalid S120 chain")

    def initial(self):
        return tdvp.initial(self.n)

    def open(self, t, cap, work):
        cfg = physical.Config(
            n=self.n,
            gamma=self.gamma,
            cap=cap,
            work=max(work, cap),
            factor_cap=min(work, max(6, cap)),
            target=t,
            opening=t,
            window=self.window,
            single=self.single,
        )
        x, _, r = physical.opening(cfg, t)
        r["compression"] = r["negative_upper"]
        return x, r

    def force(self, x, t, cap, work, solver_cfg, prior=None):
        problem = Problem(x, x, "none", 1e-12)
        if self.source == "direct":
            b = projected_source(x, problem.space, self.gamma)
            source_bond = 0
        elif self.source == "materialized":
            source = physical.generator(tdvp.multiply(x, x), self.gamma)
            b = problem.space.encode(source)
            source_bond = source.bond_dimension()
        else:
            raise ValueError("unknown S120 source contraction")
        seed = None
        if self.excitation_until and 0 < t <= self.excitation_until:
            seed = problem.space.encode(excitation_prior(x, t, work))
        elif self.warm and prior is not None:
            seed = problem.space.encode(prior)
        # A common factor preserves K v=b while avoiding exponentially small norms.
        scalar = np.exp2(0.5 * self.n)
        v, info = solve(
            lambda z: scalar * problem.apply(z),
            scalar * b,
            initial=seed,
            precondition=metric(problem, self.metric),
            config=solver_cfg,
        )
        radial = problem.space.encode(x)
        f = hermitian_round(problem.space.decode(v - (v @ radial) * radial), work)
        info.update(
            dimension=len(b),
            force_bond=f.bond_dimension(),
            source_bond=source_bond,
        )
        return f, info

    def add(self, x, y, c=1.0):
        return tn.add(x, y, beta=c)

    def scale(self, x, c):
        return tn.scale(x, c)

    def norm(self, x):
        return tn.norm(x)

    def distance(self, x, y):
        return tn.distance(x, y)

    def retract(self, x, cap):
        if not self.fast_round:
            norm = tn.norm(x)
            if not norm > 0 or not np.isfinite(norm):
                raise ArithmeticError("nonfinite or zero S120 root")
            raw = tn.scale(x, 1 / norm)
            y = hermitian_round(raw, cap, normalize=True)
            return y, tn.distance(raw, y)
        # A real Pauli TT-SVD preserves Hermiticity. The discarded pieces from
        # successive orthogonal cuts are mutually orthogonal, so one sweep gives
        # both the normalized root and its distance from the normalized input.
        y = tn.MPS(x.n, max_bond=cap)
        y.tensors = []
        for j, a in enumerate(x.tensors):
            z = np.einsum("ps,asb->apb", _PAULI.reshape(4, 4).conj(), a)
            u, v = z.real, z.imag
            if j == 0:
                z = np.concatenate([u, v], axis=2)
            elif j == x.n - 1:
                z = np.concatenate([u, -v], axis=0)
            else:
                z = np.concatenate(
                    [np.concatenate([u, v], axis=2), np.concatenate([-v, u], axis=2)],
                    axis=0,
                )
            y.tensors.append(z)
        y.center = y.n - 1
        y.move_center(0)
        discarded = 0.0
        for j in range(y.n - 1):
            a = y.tensors[j]
            u, s, vh = np.linalg.svd(
                a.reshape(a.shape[0] * 4, a.shape[2]), full_matrices=False
            )
            rank = max(1, min(cap, int(np.sum(s > 1e-13 * s[0]))))
            discarded += float(np.sum(s[rank:] ** 2))
            y.tensors[j] = u[:, :rank].reshape(a.shape[0], 4, rank)
            y.tensors[j + 1] = np.tensordot(
                s[:rank, None] * vh[:rank], y.tensors[j + 1], axes=(1, 0)
            )
        kept = float(np.linalg.norm(y.tensors[-1]))
        if not kept > 0 or not np.isfinite(kept + discarded):
            raise ArithmeticError("nonfinite or zero S120 root")
        y.tensors[-1] /= kept
        y.center = y.n - 1
        y.tensors = [
            np.einsum("ps,apb->asb", _PAULI.reshape(4, 4), a) for a in y.tensors
        ]
        ratio = discarded / (kept * kept + discarded)
        distance = np.sqrt(2 * ratio / (1 + np.sqrt(max(0.0, 1 - ratio))))
        return y, float(distance)

    def bond(self, x):
        return x.bond_dimension()

    def linear(self, x):
        return physical.generator(x, self.gamma)

    def propagate(self, x, h):
        return physical.channel(x, h, self.gamma)

    def positivity(self, x):
        # The partial trace divided by sqrt(d_complement) is a Frobenius contraction.
        # A negative principal value of it is a necessary violation of positivity.
        scaled = [a / np.sqrt(2.0) for a in x.tensors]
        negative = 0.0
        width = min(2, self.n)
        for first in {0, (self.n - width) // 2, self.n - width}:
            small = reduced(scaled, first, width) * np.exp2(0.5 * width)
            eig = np.linalg.eigvalsh((small + small.conj().T) * 0.5)
            negative = max(negative, float(np.linalg.norm(np.minimum(eig, 0.0))))
        return dict(negative=negative, checked="three reduced two-site roots")
