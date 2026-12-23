"""Opt-in endpoint S-II-P in a compressed spatial tangent. No physical observers."""

from dataclasses import dataclass, replace
from time import perf_counter as tick
import numpy as np
from ..compact_siip import ranked, rank_tail, adaptive as old
from ..compact_siip.orbit import orbit
from factor_tdvp.tangent_solver import tn

norm = np.linalg.norm


@dataclass(frozen=True)
class Policy:
    orbit: bool = False
    cap: int = 76
    high: int = 128
    incoming: float = 0.0019
    cut: float = 0.0007
    rtol: float = 0.005
    iterations: int = 17
    steps: int = 2
    adaptive: bool = True
    tighten: bool = True
    seed: float = 0.0
    local: float = 0.0027
    scale: float = 1.0
    first_only: bool = False
    increment: bool = True


def local_density(y, l, w):
    a = old.tt(y)
    a.move_center(l)
    q = a.tensors[l]
    for b in a.tensors[l + 1 : l + w]:
        q = (q.reshape(-1, len(b)) @ b.reshape(len(b), -1)).reshape(len(q), -1, b.shape[2])
    r = q.reshape(len(q), *([2] * (2 * w)), -1)
    x = r.transpose(*range(1, 2 * w + 1, 2), 0, *range(2, 2 * w + 1, 2), 2 * w + 1).reshape(
        2**w, -1
    )
    return x @ x.conj().T


def check(y, op, p):
    l = min(op)
    w = max(op) - l + 1
    if w > 3:
        w = 1
    a = local_density(y, l, w)
    g = np.ones((1, 1))
    for k in range(l, l + w):
        g = np.kron(g, op.get(k, np.eye(2)))
    b = (1 - p) * a + p * (g @ a @ g.conj().T)
    return lambda z: norm(local_density(z, l, w) - b) / norm(b)


def solve(x, op, end, p, cap, remaining):
    h = -0.5 * np.expm1(-2 * end)
    # The small-exposure seed has the square-root scaling of a rank opening.
    # For finite mixtures interpolate toward equal weights at half mixing.
    seed = p.seed or (1.0 / np.sqrt(1 - h) if h < 0.04 else 0.51 + 1.80 * h)
    cfg = ranked.Policy(
        cap=cap,
        newton=p.steps,
        rtol=p.rtol * p.scale,
        iterations=p.iterations,
        seed=seed,
        tol=p.cut * p.scale,
        newton_tol=p.cut * p.scale,
        workspace=8000000,
        inexact=0.0,
        retry=False,
        local=False,
        incremental=p.increment,
    )
    r = ranked.Runner(cfg, remaining)
    r.accept(0.0, x.tensors)
    r.engine = "midpoint"
    s = r.info
    s.update(seed=seed, chosen_cap=cap, local_checks=[], corrections=[], steps_requested=p.steps)
    try:
        t = tick()
        r.tiles = old.fits(x.n)
        g = list(old.jump_cores(x.n, op))
        g[0][0, :, :, 0] *= h
        g[0][0, :, :, 1] *= -(1 - h)
        cls = old.Rails if r.tiles else old.FactorizedSource
        r.width = 2
        r.goal = cls(g)
        r.source = cls([np.eye(4).reshape(1, 4, 4, 1)] * x.n)
        image = list(x.tensors)
        for i, u in op.items():
            image[i] = np.kron(u, u.conj()) @ image[i]
        test = check(x.tensors, op, h)
        s["setup_s"] += tick() - t
        z = r.mix(x, (seed * np.sqrt(h), old.tt(image)))
        for k in range(p.steps):
            if k:
                r.p = replace(
                    cfg, rtol=min(0.008, 1.2 * cfg.rtol), iterations=min(p.iterations, 15)
                )
            v = r.force(z, x)
            mag = tn.norm(v)
            s["corrections"].append(mag)
            s["newton_update"] = mag
            if p.increment:
                # Compress the small update before adding it to the root.
                t = tick()
                a, _ = ranked._pauli(v)
                b, _, info = ranked.scaling._round_pauli(
                    a, 2 * cap, False, min(0.075, 0.21 * cfg.tol / max(mag, 1e-20))
                )
                s["details"][-1].update(
                    update_cut=info["force_cut_norm"], update_rank=b.bond_dimension()
                )
                s["retract_s"] += tick() - t
                v = b
            z = r.mix(z, (1.0, v))
            t = tick()
            e = test(z.tensors)
            s["local_checks"].append(e)
            s["check_s"] = s.get("check_s", 0.0) + tick() - t
            if p.first_only or (
                p.adaptive
                and mag < 0.065 * np.sqrt(p.scale)
                and e < p.local * p.scale
                and s["max_res"] < 0.021
            ):
                break
        r.check()
        r.accept(end, z.tensors)
    except TimeoutError:
        s["status"] = "budget"
    except (ArithmeticError, np.linalg.LinAlgError) as e:
        s["status"] = str(e)
    return r.finish()


def expose(y, op, end, *, policy=Policy(), seconds=None):
    start = tick()
    p = policy
    if not op or not np.isfinite(end) or end <= 0 or not 1 <= p.cap <= p.high or p.steps < 1:
        raise ValueError("invalid exposure parameters")
    for i, u in op.items():
        if not 0 <= i < len(y) or u.shape != (2, 2):
            raise ValueError("bad support")
        a = np.kron(u, u.conj())
        if norm(a @ a - np.eye(4)) + norm(u.conj().T @ u - np.eye(2)) > 1e-10:
            raise ValueError("requires involutory unitary conjugation")
    if p.orbit:
        special = orbit(y, op, end, 0.001)
        if special is not None:
            return special

    def left():
        return None if seconds is None else max(0.0, seconds - (tick() - start))

    def pre(cap, tol):
        z, shift, tails, g = rank_tail.compress(old.tt(y), cap, tol, 4)
        return z, dict(shift=shift, tails=tails, pre_rank=z.bond_dimension(), cap=cap, tol=tol)

    # Bound the cost of a cubic spatial environment separately from the
    # fixed-size tile kernel. The threshold uses the existing backend test.
    if not old.fits(len(y)) and p.high > max(96, p.cap):
        p = replace(p, high=max(96, p.cap))
    x, initial = pre(p.cap, p.incoming * p.scale)
    cuts = [initial]
    cap = p.cap
    if p.adaptive:
        cap = min(p.cap, 44 if x.bond_dimension() <= 59 and p.scale >= 0.9 else p.cap)
    if p.tighten and initial["shift"] > 0.0045 * p.scale and p.cap < p.high:
        cap = p.high
        x, expanded = pre(cap, p.incoming * p.scale * 0.7)
        cuts.append(expanded)
    pretime = tick() - start
    path, s = solve(x, op, end, p, cap, left())
    tries = []
    if (
        p.tighten
        and s["status"] == "complete"
        and cap < p.high
        and (s["compression"] > 0.005 * p.scale or s["local_checks"][-1] > 0.004 * p.scale)
    ):
        tries.append(s)
        x, late = pre(p.high, p.incoming * p.scale * 0.5)
        cuts.append(late)
        path, s = solve(
            x, op, end, replace(p, scale=p.scale * 0.55, adaptive=False), p.high, left()
        )
    s.update(
        pre=pretime, pre_cuts=cuts, attempts=tries, orbit_allowed=p.orbit, seconds=tick() - start
    )
    if seconds is not None and s["seconds"] > seconds:
        s["status"] = "budget"
    return [(0.0, y)] + path[1:], s
