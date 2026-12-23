"""Generic rank/step controls and a one-center implicit finite-channel Galerkin solve."""

from time import perf_counter
from dataclasses import dataclass
import numpy as np
from ...compact_siip import ranked, site, adaptive
from ...pump_scaling.kernels import _pauli
from ...projected import _COORDS as C


@dataclass(frozen=True)
class Policy(ranked.Policy):
    center: bool = True
    center_limit: int = 1280


def policy(arm="tuned"):
    if arm == "tuned":
        return Policy(
            tol=1.3e-4,
            rtol=1.5e-4,
            motion=0.26,
            curvature=0.0018,
            iterations=34,
            inexact=3e-6,
            newton=4,
            seed=0.5,
        )
    if arm == "coarse":
        return Policy(
            tol=2.5e-4,
            rtol=4e-4,
            motion=0.30,
            curvature=0.0025,
            iterations=26,
            inexact=1e-5,
            newton=4,
            seed=0.5,
        )
    if arm == "center":
        return Policy()
    raise ValueError("invalid profile")


def evolve(*a, **kw):
    return ranked.evolve(*a, **kw)


def center_solve(y, op, end, p):
    if len(op) != 1 or end > 0.05 or end <= 0:
        return None
    j, u = next(iter(op.items()))
    if y[j].size > p.center_limit:
        return None
    g = np.kron(u, u.conj())
    if np.linalg.norm(g @ g - np.eye(4)) + np.linalg.norm(g.conj().T @ g - np.eye(4)) > 1.0e-10:
        return None
    x, real = _pauli(adaptive.tt(y))
    if not real:
        return None
    x.move_center(0)
    x.move_center(j)
    q = x.tensors
    l = site.triples(q[:j])[-1]
    r = site.triples(site.flip(q[j + 1 :]))[-1]
    t = q[j].copy()
    prob = -0.5 * np.expm1(-2 * end)
    noise = prob * ((C.conj() @ g @ C.T).real - np.eye(4))
    base = None
    work = 0
    for k in range(3):
        m = site.metric(l, r, t)
        work += 1
        z = (m @ t.ravel()).reshape(t.shape)
        if base is None:
            base = z + noise @ z
            scale = np.linalg.norm(base)
        residual = base - z
        rel = np.linalg.norm(residual) / scale
        if rel <= 2.0e-6:
            break
        if k == 2:
            return None
        delta = np.linalg.solve(m * 2, residual.ravel()).reshape(t.shape)
        if not np.isfinite(delta).all() or np.linalg.norm(delta) > 0.08:
            return None
        t += delta
    q[j] = t / np.linalg.norm(t)
    return site.physical(q), rel, k, work, t.size


def expose(y, op, end, *, policy, seconds=None):
    start = perf_counter()
    if policy.center:
        try:
            result = center_solve(y, op, end, policy)
        except np.linalg.LinAlgError:
            result = None
        if result:
            z, rel, k, work, d = result
            out = ranked.Runner(policy, seconds)
            out.engine = "center"
            out.accept(0.0, y)
            out.info.update(
                forces=work,
                solves=k,
                max_res=float(rel),
                max_dim=d,
                solve_s=perf_counter() - start,
                scratch_bytes=d * d * 32,
            )
            out.accept(end, z)
            path, info = out.finish()
            info["seconds"] = perf_counter() - start
            return path, info
    dt = perf_counter() - start
    path, info = ranked.expose(
        y, op, end, policy=policy, seconds=None if seconds is None else max(0, seconds - dt)
    )
    info["center_trial_s"] = dt
    info["seconds"] = perf_counter() - start
    return path, info
