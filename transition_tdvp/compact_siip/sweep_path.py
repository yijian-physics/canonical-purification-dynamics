"""One-site spatial S-II-P for smooth fixed-rank continuations.

The physical root and generator always use paired qubit indices.
Stage sizes are independent of observation clocks. The cubic extension
integrates the same three stage derivatives to every requested clock.
"""

from dataclasses import dataclass
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn
from ..general_offcritical.solver import solve
from ..loss_siip.pump import OneSpace, one_source
from ..pump_scaling.kernels import round_root, round_tangent, sylvester_action
from ..unified_siip.solver import SolverConfig
from .adaptive import tt
from .scaling import rss
from .source import FactorizedSource
from .sweep_action import SweepAction


@dataclass(frozen=True)
class PathPolicy:
    max_step: float = 0.25
    iterations: int = 16
    rtol: float = 2.0e-4
    tol: float = 1.0e-5
    workspace: int = 6_000_000
    cache_mib: int = 640
    rss_mib: int = 2048
    streamed: bool = True


def weights(d):
    # Integral from 0 to d of the Lagrange basis at (0,1/2,3/4).
    return (
        d - 5 * d * d / 3 + 8 * d**3 / 9,
        3 * d * d - 8 * d**3 / 3,
        -4 * d * d / 3 + 16 * d**3 / 9,
    )


def evolve(y, times, g, policy=PathPolicy(), seconds=None):
    start = perf_counter()
    if len(times) < 2 or not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0):
        raise ValueError("expected increasing clocks")
    if policy.max_step <= 0 or policy.iterations <= 0 or policy.tol <= 0:
        raise ValueError("invalid controls")
    supplied = tt(y)
    cap = supplied.bond_dimension()
    x, initial_cut = round_root(supplied, cap, policy.tol * 0.05)
    gen = FactorizedSource(g)
    if len(gen.cores) != x.n:
        raise ValueError("generator length")
    stats = dict(
        status="complete",
        initial_cut=initial_cut,
        cap=cap,
        forces=[],
        cuts=[],
        checkpoints=[],
        action_s=0.0,
        action_calls=0,
        work_rank=cap,
        source_s=0.0,
        setup_s=0.0,
        solve_s=0.0,
        retract_s=0.0,
    )
    states = [(times[0], x.tensors)]

    def check():
        if seconds is not None and perf_counter() - start >= seconds:
            raise TimeoutError()
        if rss() > policy.rss_mib:
            raise ArithmeticError("RSS limit")

    def force(root, prior):
        check()
        stamp = perf_counter()
        space = OneSpace(root)
        f = space.frame
        # Leading open tile in either direction, before source assembly.
        peak = 0
        total = 0
        for j, (a, w) in enumerate(zip(root.tensors, gen.cores)):
            l, r = a.shape[0], a.shape[2]
            u, v = w.shape[0], w.shape[-1]
            peak = max(peak, 4 * max(f.ranks[j : j + 2]) * max(l, r) ** 2 * max(u, v))
            total += f.ranks[j + 1] * v * r * r
        if peak > policy.workspace or 16 * total > policy.cache_mib * 2**20:
            raise ArithmeticError("source limit")
        tick = perf_counter()
        b = one_source(root, space, gen.cores)
        src = perf_counter() - tick
        stats["source_s"] += src
        check()
        a = (
            SweepAction(space, root, policy.workspace, policy.cache_mib)
            if policy.streamed
            else sylvester_action(space, root)
        )
        guess = None if prior is None else space.encode(prior)
        stats["setup_s"] += perf_counter() - stamp - src
        warm = guess is not None
        tick = perf_counter()

        def mv(v):
            check()
            at = perf_counter()
            result = a(v)
            stats["action_s"] += perf_counter() - at
            stats["action_calls"] += 1
            return result

        cfg = SolverConfig(iterations=policy.iterations, rtol=policy.rtol)
        try:
            v, log = solve(mv, b, initial=guess, config=cfg)
        finally:
            elapsed = perf_counter() - tick
            stats["solve_s"] += elapsed
        retract = perf_counter()
        radial = space.encode(root)
        v -= (radial @ v) * radial
        vel, cut = round_tangent(space, v, 2 * cap, relative_tol=policy.tol * 0.1, return_info=True)
        stats["retract_s"] += perf_counter() - retract
        stats["forces"].append(
            dict(
                **log,
                dim=space.dimension,
                bond=root.bond_dimension(),
                source_s=src,
                solve_s=elapsed,
                total_s=perf_counter() - stamp,
                cache_bytes=getattr(a, "cache_bytes", 0),
                scratch_bytes=getattr(a, "scratch_bytes", 0),
                source_cache=16 * total,
                source_peak=16 * peak,
                warm=warm,
                speed=np.linalg.norm(v),
                velocity_cut=cut["force_cut_norm"],
            )
        )
        return vel

    def mix(x, *terms):
        check()
        retract = perf_counter()
        for c, m in terms:
            x = tn.add(x, m, beta=c)
        z, d = round_root(x, cap, policy.tol)
        stats["work_rank"] = max(stats["work_rank"], x.bond_dimension())
        stats["retract_s"] += perf_counter() - retract
        stats["cuts"].append(d)
        return z

    cur = times[0]
    k = None
    try:
        parts = int(np.ceil((times[-1] - cur) / policy.max_step - 1.0e-12))
        for end in np.linspace(cur, times[-1], max(1, parts) + 1)[1:]:
            h = end - cur
            k1 = force(x, k)
            if h * tn.norm(k1) > 0.25:
                raise ArithmeticError("fast motion")
            k2 = force(mix(x, (h * 0.5, k1)), k1)
            k = force(mix(x, (h * 0.75, k2)), k2)
            for u in sorted({end, *(t for t in times if cur < t < end and end - t > 1.0e-14)}):
                co = weights((u - cur) / h)
                z = mix(x, *[(h * c, m) for c, m in zip(co, (k1, k2, k))])
                check()
                states.append((u, z.tensors))
                stats["checkpoints"].append(
                    (perf_counter() - start, len(stats["forces"]), stats["action_calls"])
                )
            x = z
            cur = end
    except TimeoutError:
        stats["status"] = "budget"
    except ArithmeticError as exc:
        stats["status"] = str(exc)
    stats.update(seconds=perf_counter() - start, rss_mib=rss())
    return states, stats
