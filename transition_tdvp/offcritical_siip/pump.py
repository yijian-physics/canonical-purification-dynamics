"""Site-uniform independent gains added to the open coherent pump, in physical S-II-P."""

from dataclasses import dataclass
from functools import lru_cache
from math import sqrt
from time import perf_counter

import numpy as np
from cp_accuracy_refinement import hermitian_round

from factor_tdvp.tangent_solver import tn
from galerkin_sylvester_tdvp.witness_anchor_preconditioner import encode_action

from ..coherent import _CREATE, _I, _generator_tensor, _super
from ..coherent_long_time.pump import PumpRoot, rates
from ..coherent_long_time.pump_schmidt import schmidt_mpo
from ..projected import _COORDS, _LEFT, _transform
from ..scalable_siip.pump import Config as BaseConfig
from ..scalable_siip.pump import gaussian_train, reduced_step
from ..spcg_galerkin_scaling.charge_frame import make_space
from ..vacuum_spatial_tdvp.pump_spatial import (
    coefficient,
    cut,
    gain,
    moments_sweep,
    normalize,
    pair_ops,
    retract_support,
)


@dataclass(frozen=True)
class Config(BaseConfig):
    """Uniform independent onsite creation rate gamma in original physical time."""

    gamma: float = 1.0
    dark: bool = False

    def __post_init__(self):
        super().__post_init__()
        if (
            not np.isfinite(self.gamma)
            or self.gamma < 0
            or (self.gamma > 0 and self.dark)
        ):
            raise ValueError(
                "onsite gain must be nonnegative and occupied modes cannot be projected away"
            )
        if self.source_mode != "direct":
            raise ValueError(
                "this modified generator uses the directly contracted source"
            )


def reference(n, t, gamma):
    """Independent analytic positive root for verification only, in the cosine modes."""
    if not np.isfinite([t, gamma]).all() or t < 0 or gamma < 0:
        raise ValueError("invalid clock or onsite rate")
    exponent = t * (rates(n) + gamma)
    return PumpRoot(np.exp(-exponent / 2), np.sqrt(-np.expm1(-exponent)))


def prepare(c, h):
    """Positive finite gain channel on the incoming vacuum."""
    if h <= 0 or not np.isfinite(h):
        raise ValueError("opening needs a finite positive duration")
    jump = np.eye(c.n)[:-1] + np.eye(c.n, k=1)[:-1]
    _, sigma, vt = np.linalg.svd(jump, full_matrices=True)
    exponent = h * (np.r_[sigma**2, 0.0] + c.gamma)
    x, gates = gaussian_train(
        vt.T, np.sqrt(-np.expm1(-exponent)), np.exp(-exponent / 2), c.work
    )
    stored = normalize(x, c.cap)
    if c.dark:
        stored = retract_support(stored, c.cap)
    return stored, dict(
        gates=gates,
        signed_opening_bound=float(np.sqrt(x.discarded_weights).sum())
        + tn.distance(x, stored),
    )


@lru_cache(maxsize=16)
def source_cores(n, gamma):
    """Fixed-bond superoperator composed with a local left multiplication."""
    bulk = _generator_tensor(True)
    # A one-site gain enters from the dual Jordan-Wigner parity prefix.
    loss = _CREATE.T @ _CREATE
    bulk[1, :, :, -1] += gamma * _super(_CREATE, _CREATE.T)
    bulk[0, :, :, -1] -= 0.5 * gamma * (_super(loss, _I) + _super(_I, loss))
    cores = (
        [bulk[:2].sum(axis=0, keepdims=True)]
        + [bulk.copy() for _ in range(n - 2)]
        + [bulk[:, :, :, -1:]]
    )
    for j in reversed(range(1, n)):
        a = cores[j]
        q, r = np.linalg.qr(a.reshape(a.shape[0], -1).T, mode="reduced")
        cores[j] = q.T.reshape(-1, 4, 4, a.shape[-1])
        cores[j - 1] = np.tensordot(cores[j - 1], r.T, axes=(-1, 0))
    for j in range(n - 1):
        a = cores[j]
        u, s, vh = np.linalg.svd(a.reshape(-1, a.shape[-1]), full_matrices=False)
        rank = max(1, np.count_nonzero(s > s[0] * 1e-14))
        cores[j] = u[:, :rank].reshape(a.shape[0], 4, 4, rank)
        cores[j + 1] = np.tensordot(
            s[:rank, None] * vh[:rank], cores[j + 1], axes=(1, 0)
        )
    left = np.array([np.kron(e.reshape(2, 2), _I) for e in np.eye(4)])
    return [
        np.einsum("ps,lsmr,ami->lpiar", _COORDS.conj(), w, left, optimize=True)
        for w in cores
    ]


def projected_rhs(x, space, gamma):
    ops = []
    for a, w in zip(x.tensors, source_cores(x.n, gamma)):
        o = np.einsum("lpiar,uaq->lupirq", w, a, optimize=True)
        ops.append(o.reshape(w.shape[0] * a.shape[0], 4, 4, w.shape[-1] * a.shape[-1]))
    return space.restrict(encode_action(space.frame, ops, x))


def current_coefficient(x, gamma):
    if gamma == 0:
        return coefficient(x, True)
    cov, cross = moments_sweep(x)
    gram = gain(x.n) + gamma * np.eye(x.n)
    vals, u = np.linalg.eigh(cov)
    rhs = 0.5 * u.T @ (cross @ gram + gram @ cross) @ u
    denom = vals[:, None] + vals[None, :]
    # Invert on the resolved numerical range, including the pumped staggered orbital.
    out = np.divide(
        rhs, denom, out=np.zeros_like(rhs), where=denom > max(1e-15, 1e-13 * max(vals))
    )
    return u @ ((out + out.T) / 2) @ u.T


def force(x, c):
    space = make_space(x)
    frame = space.frame
    left = [np.einsum("asb,ist->aitb", a, _LEFT) for a in x.tensors]
    b = projected_rhs(x, space, c.gamma)
    calls = 0

    def apply(v):
        nonlocal calls
        calls += 1
        return 2 * encode_action(frame, left, frame.decode(v)).real

    start = np.zeros_like(b)
    if c.predictor:
        rails = [
            np.einsum("ps,lsir->lpir", _COORDS.conj(), o, optimize=True)
            for o in pair_ops(c.n, current_coefficient(x, c.gamma))
        ]
        start = encode_action(frame, rails, x).real
    residual = b - apply(start) if c.predictor else b.copy()
    normb = np.linalg.norm(b)
    initial = err = np.linalg.norm(residual)
    directions, images = [], []
    v = start
    tolerance = max(2e-14, c.rtol * normb)
    if err > tolerance:
        w = apply(residual)
        radius = (
            c.trust * np.linalg.norm(start)
            if c.predictor and c.trust is not None and np.linalg.norm(start) > 0
            else None
        )
        for _ in range(c.iterations):
            for _pass in range(2):
                for q in directions:
                    w = w - np.dot(w, q) * q
            norm = np.linalg.norm(w)
            if norm <= 1e-14 * max(normb, 1e-15):
                break
            q = w / norm
            directions.append(q)
            w = apply(q)
            images.append(w.copy())
            y, _ = reduced_step(images, residual, c.damp, radius)
            v = start + np.column_stack(directions) @ y
            err = np.linalg.norm(residual - np.column_stack(images) @ y)
            if err <= tolerance:
                break
    radial = space.encode(x)
    stored = hermitian_round(space.decode(v - np.dot(v, radial) * radial), c.work)
    post = 2 * encode_action(frame, left, _transform(stored, _COORDS.conj())).real
    return stored, dict(
        dimension=space.dimension,
        iterations=len(images),
        matvecs=calls,
        source_norm=float(normb),
        initial_residual=float(initial),
        krylov_residual=float(err),
        stored_residual=float(np.linalg.norm(post - b)),
    )


def step(c, t, x, h, deadline=np.inf):
    """One physical-site Runge--Kutta proposal in sqrt(t)."""
    if t <= 0 or h <= 0 or x.n != c.n or not np.isfinite([t, h]).all():
        raise ValueError("invalid smooth proposal")
    s = sqrt(t)
    ds = h / (s + sqrt(t + h))
    mid = s + ds / 2
    stages = []

    def velocity(state):
        if perf_counter() >= deadline:
            raise TimeoutError("pump physical solve time budget")
        f, rec = force(state, c)
        stages.append(rec)
        return f

    f = velocity(x)
    g = velocity(normalize(tn.add(x, f, beta=s * ds), c.cap))
    if c.order == 2:
        raw = tn.add(x, g, beta=2 * mid * ds)
    else:
        q = velocity(normalize(tn.add(x, g, beta=mid * ds), c.cap))
        k = velocity(normalize(tn.add(x, q, beta=2 * mid * ds), c.cap))
        ends = tn.add(f, k, alpha=s, beta=s + ds)
        mids = tn.add(g, q, alpha=2 * mid, beta=2 * mid)
        raw = tn.add(x, cut(tn.add(ends, mids), max(c.work, 2 * c.cap)), beta=ds / 3)
    stored = normalize(raw, c.cap)
    if c.dark:
        stored = retract_support(stored, c.cap)
    return stored, stages


def signed_interval(x, t, gamma, witness_bond):
    """Compare the stored signed root to an independent bounded positive-root construction."""
    witness, info = schmidt_mpo(reference(x.n, t, gamma), witness_bond)
    err = tn.distance(x, witness)
    rad = info["signed_export_upper"]
    return dict(lower=max(0.0, err - rad), upper=err + rad, reference_radius=rad)


def evolve(c, times, *, target=None, witness_bond=48, retries=3):
    """Stream a connected path; optional vacuum-anchor bound vetoes inaccurate proposals."""
    times = sorted(set(float(q) for q in times))
    if not times or not np.isfinite(times).all() or min(times) < 0:
        raise ValueError("expected nonnegative physical stopping times")
    if target is not None and (
        not np.isfinite(target) or target <= 0 or witness_bond < 1 or retries < 0
    ):
        raise ValueError("invalid verification budget")
    t = elapsed = 0.0
    x = tn.vacuum(c.n)
    yield t, x, dict(kind="vacuum", accepted=True, stages=[], evolution_seconds=elapsed)
    for end in times:
        while t < end:
            h = (
                min(c.opening, end)
                if t == 0
                else min(
                    end - t,
                    c.max_dt,
                    min(c.relative * sqrt(t), c.mesh)
                    * (2 * sqrt(t) + min(c.relative * sqrt(t), c.mesh)),
                )
            )
            for attempt in range(retries + 1):
                start = perf_counter()
                if elapsed >= c.seconds or t + h == t:
                    raise TimeoutError("pump physical solve time budget")
                if t == 0:
                    y, extra = prepare(c, h)
                    stages = []
                else:
                    y, stages = step(c, t, x, h, start + c.seconds - elapsed)
                    extra = {}
                elapsed += perf_counter() - start
                t1 = end if h == end - t else t + h
                if target is not None:
                    tick = perf_counter()
                    check = signed_interval(y, t1, c.gamma, witness_bond)
                    extra.update(check, check_seconds=perf_counter() - tick)
                ok = target is None or extra["upper"] <= target
                receipt = dict(
                    kind="opening" if t == 0 else "smooth",
                    stages=stages,
                    accepted=ok,
                    proposed=t1,
                    evolution_seconds=elapsed,
                    **extra,
                )
                if ok:
                    x, t = y, t1
                    yield t, x, receipt
                    break
                yield t, x, receipt
                if attempt == retries:
                    return
                h /= 2
