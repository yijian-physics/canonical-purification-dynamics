"""Physical-site S-II-P with a projected, trust-region Krylov correction for the pump.

The production path has only paired-site MPOs, tangent coordinates, finite-label
transfer matrices and single-particle arrays. References belong in pump_study.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import tn
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action

from ..projected import _COORDS, _LEFT, _transform
from ..spcg_galerkin_scaling.charge_frame import make_space
from ..vacuum_spatial_tdvp.pump_projected import rhs as projected_source
from ..vacuum_spatial_tdvp.pump_spatial import (
    coefficient,
    cut,
    normalize,
    pair_ops,
    retract_support,
)


@dataclass(frozen=True)
class Config:
    n: int = 4
    cap: int = 16
    work: int = 24
    opening: float = 0.001
    mesh: float = 0.065
    relative: float = 0.17
    max_dt: float = 0.5
    order: int = 4
    iterations: int = 3
    rtol: float = 1e-4
    damp: float = 1e-8
    trust: float | None = 0.15
    predictor: bool = True
    source_mode: str = "direct"
    source_tolerance: float = 1e-5
    dark: bool = True
    seconds: float = 180.0

    def __post_init__(self):
        if any(
            not isinstance(k, (int, np.integer))
            for k in (self.n, self.cap, self.work, self.iterations, self.order)
        ):
            raise ValueError("site count, ranks and budgets must be integral")
        if (
            self.source_mode not in ("direct", "hybrid")
            or not 0 < self.source_tolerance < 1
        ):
            raise ValueError("invalid projected source mode or error allowance")
        if (
            self.n < 2
            or min(self.cap, self.work, self.iterations) < 1
            or self.order not in (2, 4)
        ):
            raise ValueError("invalid size, bond, order or Krylov budget")
        if any(
            not np.isfinite(v) or v <= 0
            for v in (
                self.opening,
                self.mesh,
                self.relative,
                self.max_dt,
                self.seconds,
                self.rtol,
            )
        ):
            raise ValueError("expected positive finite clock and tolerance parameters")
        if (
            self.damp < 0
            or not np.isfinite(self.damp)
            or (
                self.trust is not None
                and (self.trust <= 0 or not np.isfinite(self.trust))
            )
        ):
            raise ValueError("invalid Krylov damping or trust radius")


def prepare(c, h):
    """Rotate the physical gain channels once, on the input vacuum only.

    An orthogonal change among creation jumps gives independent Bernoulli gains.
    Adjacent physical Givens gates turn the positive diagonal root into a site
    train. Each local SVD tail is a Frobenius error, propagated by unitaries.
    """
    if h <= 0 or not np.isfinite(h):
        raise ValueError("the finite channel requires a positive finite duration")
    jump = np.eye(c.n)[:-1] + np.eye(c.n, k=1)[:-1]
    _, singular, vt = np.linalg.svd(jump, full_matrices=True)
    exponent = h * np.r_[singular**2, 0.0]
    x, gates = gaussian_train(
        vt.T, np.sqrt(-np.expm1(-exponent)), np.exp(-exponent / 2), c.work
    )
    stored = normalize(x, c.cap)
    if c.dark:
        stored = retract_support(stored, c.cap)
    truncation = float(np.sqrt(x.discarded_weights).sum())
    displacement = tn.distance(x, stored)
    return stored, {
        "gates": gates,
        "opening_work_bond": x.bond_dimension(),
        "unitary_discard": truncation,
        "final_displacement": displacement,
        "opening_signed_upper": truncation + displacement,
    }


def paired_gate(x, site, gate):
    """Two-site unitary with a robust local SVD fallback for tiny singular values."""
    try:
        x.apply_gate(site, 2, gate)
        return
    except np.linalg.LinAlgError:
        # With width two the failed SVD leaves all bond factors intact.
        # Moving the gauge again is harmless if center movement completed.
        from scipy.linalg import svd
    x.move_center(site)
    a, b = x.tensors[site : site + 2]
    dl, dr = a.shape[0], b.shape[-1]
    block = np.tensordot(a, b, axes=(-1, 0)).reshape(dl, 16, dr)
    rotated = np.einsum("ij,ajb->aib", gate, block).reshape(4 * dl, 4 * dr)
    u, s, vh = svd(rotated, full_matrices=False, lapack_driver="gesvd")
    rank = max(1, min(x.max_bond, int(np.sum(s > 1e-13 * s[0]))))
    x.discarded_weights.append(float(np.sum(s[rank:] ** 2)))
    x.tensors[site] = u[:, :rank].reshape(dl, 4, rank)
    x.tensors[site + 1] = (s[:rank, None] * vh[:rank]).reshape(rank, 4, dr)
    x.center = site + 1


def gaussian_train(modes, p, q, work):
    """Rotate a normalized positive mode product to a bounded physical-site tensor train.

    p and q are positively signed square-root occupations and holes, respectively.
    The sum of square roots of the canonical discarded weights encloses its error.
    """
    x = tn.MPS(len(p), max_bond=work)
    x.tensors = [np.array([b, 0, 0, a]).reshape(1, 4, 1) for a, b in zip(p, q)]
    modes = modes.copy()
    rotations = []
    for j in range(len(p) - 1):
        for i in range(len(p) - 1, j, -1):
            u, v = modes[i - 1 : i + 1, j]
            scale = np.hypot(u, v)
            if scale:
                g = np.array([[u, v], [-v, u]]) / scale
                modes[i - 1 : i + 1] = g @ modes[i - 1 : i + 1]
                rotations.append((i - 1, g.T))
    # Residual column signs commute with the diagonal initial root.
    for site, g in reversed(rotations):
        gate = np.eye(4)
        gate[np.ix_([2, 1], [2, 1])] = g
        paired = (
            np.kron(gate, gate)
            .reshape((2,) * 8)
            .transpose(0, 2, 1, 3, 4, 6, 5, 7)
            .reshape(16, 16)
        )
        paired_gate(x, site, paired)
    return x, len(rotations)


def reduced_step(images, residual, damping, radius):
    """Least squares on orthonormal Krylov directions with an optional norm ball."""
    u, s, vh = np.linalg.svd(np.column_stack(images), full_matrices=False)
    weights = s * (u.T @ residual)

    def solution(lam):
        denom = s * s + damping * damping + lam
        return vh.T @ np.divide(
            weights, denom, out=np.zeros_like(weights), where=denom > 0
        )

    y = solution(0)
    if radius is None or np.linalg.norm(y) <= radius:
        return y, False
    high = max(np.linalg.norm(weights) / radius, np.finfo(float).tiny)
    low = 0.0
    for _ in range(48):
        mid = (low + high) / 2
        if np.linalg.norm(solution(mid)) > radius:
            low = mid
        else:
            high = mid
    return solution(high), True


def force(x, c):
    """Solve the directly projected Sylvester equation in its physical two-site chart."""
    space = make_space(x)
    frame = space.frame
    ops = [np.einsum("asb,ist->aitb", core, _LEFT) for core in x.tensors]
    tick = perf_counter()
    method = "direct"
    source_bound = 0.0
    b = None
    if c.source_mode == "hybrid":
        from ..optimized_comparison.pump import physical_source

        try:
            approximate, budget = physical_source(x, c.work)
        except ArithmeticError:
            # The bounded bidirectional QR declined its requested temporary panel.
            approximate = None
        if approximate is not None:
            coordinates = space.encode(approximate)
            absolute = budget["source_fro_radius"]
            if absolute <= c.source_tolerance * max(
                1e-15, np.linalg.norm(coordinates) - absolute
            ):
                b = coordinates
                source_bound = absolute
                method = "bounded MPO"
    if b is None:
        b = projected_source(space, x)
    source_time = perf_counter() - tick
    calls = 0

    def apply(v):
        nonlocal calls
        calls += 1
        return 2 * encode_action(frame, ops, frame.decode(v)).real

    v0 = np.zeros_like(b)
    predictor_time = 0.0
    if c.predictor:
        tick = perf_counter()
        # All moments are contracted from the current physical numerical root.
        rails = [
            np.einsum("ps,lsir->lpir", _COORDS.conj(), o, optimize=True)
            for o in pair_ops(x.n, coefficient(x, True))
        ]
        v0 = encode_action(frame, rails, x).real
        predictor_time = perf_counter() - tick
    r = b - apply(v0) if c.predictor else b.copy()
    initial = np.linalg.norm(r)
    target = max(2e-14, c.rtol * np.linalg.norm(b))
    basis, images = [], []
    active = False
    final = initial
    v = v0.copy()
    if initial > target:
        # Starting in range(K) fixes the Euclidean null gauge of the *correction*.
        w = apply(r)
        radius = (
            c.trust * np.linalg.norm(v0)
            if c.predictor and c.trust is not None and np.linalg.norm(v0) > 0
            else None
        )
        for _ in range(c.iterations):
            # Two passes protect orthogonality for small near-null eigenvalues.
            for _pass in range(2):
                for q in basis:
                    w = w - np.dot(q, w) * q
            norm = np.linalg.norm(w)
            if norm <= 1e-14 * max(np.linalg.norm(b), 1e-15):
                break
            q = w / norm
            basis.append(q)
            w = apply(q)
            images.append(w.copy())
            y, active = reduced_step(images, r, c.damp, radius)
            v = v0 + np.column_stack(basis) @ y
            final = np.linalg.norm(r - np.column_stack(images) @ y)
            if final <= target:
                break
    normal = space.encode(x)
    radial = np.dot(normal, v)
    uncut = space.decode(v - radial * normal)
    from cp_accuracy_refinement import hermitian_round

    stored = hermitian_round(uncut, c.work)
    # A cut can leave the chart. Audit K against the actual physical force.
    test = 2 * encode_action(frame, ops, _transform(stored, _COORDS.conj())).real
    return stored, {
        "dimension": space.dimension,
        "iterations": len(basis),
        "matvecs": calls,
        "projected_rhs": float(np.linalg.norm(b)),
        "source_method": method,
        "source_abs_radius": float(source_bound),
        "initial_residual": float(initial),
        "krylov_residual": float(final),
        "stored_residual": float(np.linalg.norm(b - test)),
        "radial": float(radial),
        "bounded_correction": bool(active),
        "source_seconds": source_time,
        "predictor_seconds": predictor_time,
        "decoded_bond": uncut.bond_dimension(),
        "stored_force_bond": stored.bond_dimension(),
    }


def step(c, t, x, h, deadline=None):
    """Return a physical RK proposal at t+h without modifying the incoming root."""
    if x.n != c.n or not np.isfinite([t, h]).all() or min(t, h) <= 0:
        raise ValueError(
            "smooth proposal requires matching size and positive physical time and width"
        )
    s = sqrt(t)
    ds = h / (sqrt(t + h) + s)
    return _step(c, s, x, h, ds, deadline)


def _step(c, s, x, h, ds, deadline):
    mid = s + ds / 2
    stages = []

    def velocity(state):
        if deadline is not None and perf_counter() >= deadline:
            raise TimeoutError("pump TDVP wall budget")
        f, log = force(state, c)
        stages.append(log)
        return f

    f = velocity(x)
    m = normalize(tn.add(x, f, beta=ds * s), c.cap)
    g = velocity(m)
    if c.order == 2:
        raw = tn.add(x, g, beta=2 * ds * mid)
    else:
        q = velocity(normalize(tn.add(x, g, beta=ds * mid), c.cap))
        k = velocity(normalize(tn.add(x, q, beta=2 * ds * mid), c.cap))
        weighted = tn.add(f, k, alpha=s, beta=s + ds)
        both = tn.add(g, q, alpha=2 * mid, beta=2 * mid)
        raw = tn.add(
            x, cut(tn.add(weighted, both), max(c.work, 2 * c.cap)), beta=ds / 3
        )
    stored = normalize(raw, c.cap)
    if c.dark:
        stored = retract_support(stored, c.cap)
    return stored, {
        "kind": "smooth",
        "stages": stages,
        "state_bond": stored.bond_dimension(),
        "physical_step": h,
    }


def evolve(c, times):
    """Yield (physical time, numerical root, receipt) at every accepted step.

    `times` supplies physical stopping points. The duration of the first finite
    channel shrinks automatically if the first requested time precedes opening.
    """
    times = sorted({float(t) for t in times})
    if not times or any(t < 0 or not np.isfinite(t) for t in times):
        raise ValueError("expected a finite nonnegative physical grid")
    x = tn.vacuum(c.n)
    yield 0.0, x, {"kind": "vacuum", "stages": []}
    positive = [t for t in times if t > 0]
    if not positive:
        return
    start = perf_counter()
    t = min(c.opening, positive[0])
    x, record = prepare(c, t)
    consumed = perf_counter() - start
    yield t, x, dict(kind="opening", stages=[], evolution_seconds=consumed, **record)
    # Wall budget counts solver work, excluding time spent by a caller on yielded snapshots.
    for end in positive:
        while t < end:
            tick = perf_counter()
            s = sqrt(t)
            ds = min(
                c.relative * s,
                c.mesh,
                sqrt(end) - s,
                c.max_dt / (sqrt(t + c.max_dt) + s),
            )
            x, record = _step(
                c, s, x, ds * (2 * s + ds), ds, deadline=tick + c.seconds - consumed
            )
            t = end if sqrt(end) - s - ds < 2e-14 else (s + ds) ** 2
            consumed += perf_counter() - tick
            yield t, x, dict(**record, evolution_seconds=consumed)
