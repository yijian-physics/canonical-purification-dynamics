"""Root-only spatial integrator for both pump Sylvester force prescriptions."""

from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from math import sqrt
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn, matrix
from ..coherent import _generator_tensor
from ..root_only_certified.coherent_algebra import multiply
from ..vacuum_spatial_tdvp.pump_spatial import (
    cut,
    opening,
    pair_action,
    coefficient,
    retract_support,
    normalize,
    real,
)


@dataclass(frozen=True)
class Settings:
    arm: str = "S-PCG"
    n: int = 4
    cap: int = 16
    work: int = 24
    mesh: float = 0.09
    stop: float = 16.0
    iterations: int = 4
    rtol: float = 0.0003
    shift: float = 1e-8
    metric: str = "product"
    assisted: bool = True
    trust: float = 0.15
    max_dt: float = 0.5
    order: int = 4
    opening: float = 0.001
    dark: bool = True
    sign_gate: bool = False
    positive_shift: bool = False
    budget: float = 120.0
    bond_min: int = 0
    repeat: int = 0
    group: str = "matched"
    split: bool = False
    chart: str = "native"
    full_source: bool = False
    relative: float = 0.22


@lru_cache(None)
def generator(n):
    bulk = _generator_tensor(True)
    cores = [
        bulk[:2].sum(axis=0, keepdims=True),
        *[bulk.copy() for _ in range(n - 2)],
        bulk[:, :, :, -1:],
    ]
    # Remove only structural redundancy of the fixed-geometry generator, at roundoff.
    for i in reversed(range(1, n)):
        a = cores[i]
        q, r = np.linalg.qr(a.reshape(a.shape[0], -1).T, mode="reduced")
        cores[i] = q.T.reshape(-1, 4, 4, a.shape[-1])
        cores[i - 1] = np.tensordot(cores[i - 1], r.T, axes=(-1, 0))
    for i in range(n - 1):
        a = cores[i]
        u, s, v = np.linalg.svd(a.reshape(-1, a.shape[-1]), full_matrices=False)
        k = max(1, np.count_nonzero(s > 1e-14 * s[0]))
        cores[i] = u[:, :k].reshape(a.shape[0], 4, 4, k)
        cores[i + 1] = np.tensordot(s[:k, None] * v[:k], cores[i + 1], axes=(1, 0))
    return tuple(cores)


def physical_source(x, work):
    squared = multiply(x, x)
    rho, first = tn.compress(squared, work, tolerance=1e-14)
    out = copy(x)
    out.tensors = []
    for w, a in zip(generator(x.n), rho.tensors):
        b = np.einsum("poiq,lir->ploqr", w, a, optimize=True)
        out.tensors.append(
            b.reshape(w.shape[0] * a.shape[0], 4, w.shape[-1] * a.shape[-1])
        )
    out.center = x.n - 1
    out.max_bond = out.bond_dimension()
    rhs, second = tn.compress(out, work, tolerance=1e-14)
    # ||D[J]||_{F->F} <= 2||J||op², and each J has squared operator norm 2.
    allowance = 4 * (x.n - 1) * first["discarded_bound"] + second["discarded_bound"]
    return real(rhs), dict(
        source_fro_radius=allowance,
        source_bond=rhs.bond_dimension(),
        source_precompression_bond=out.bond_dimension(),
        square_bond=squared.bond_dimension(),
    )


def adaptive_retraction(raw, cfg, cap):
    candidate = normalize(raw, cap)
    loss = (
        tn.distance(raw, tn.scale(candidate, tn.overlap(candidate, raw).real))
        if cfg.bond_min
        else 0.0
    )
    if cfg.bond_min and loss > 3e-5 and cap < cfg.cap:
        cap = min(cfg.cap, max(cap + 2, 2 * cap))
        candidate = normalize(raw, cap)
    if cfg.dark:
        candidate = retract_support(candidate, cap)
    if cfg.bond_min and cap > cfg.bond_min:
        proposed = max(cfg.bond_min, cap // 2)
        rounded = normalize(candidate, proposed)
        if tn.distance(rounded, candidate) < 3e-7:
            candidate = retract_support(rounded, proposed) if cfg.dark else rounded
            cap = proposed
    return candidate, cap, loss


def evolve(cfg, grid, ledger=None, resume=None):
    from .forces import solve_force

    if (
        cfg.n < 2
        or cfg.cap < 1
        or cfg.work < 1
        or cfg.iterations < 1
        or cfg.max_dt <= 0
        or cfg.order not in (2, 4)
    ):
        raise ValueError("invalid configuration")
    if not 0 < cfg.opening < cfg.stop:
        raise ValueError("opening must precede horizon")
    if cfg.bond_min > cfg.cap:
        raise ValueError("minimum exceeds maximum bond")
    cap = cfg.bond_min or cfg.cap
    start = perf_counter()
    if resume is None:
        x = tn.vacuum(cfg.n)
        yield (
            0.0,
            x,
            dict(
                kind="vacuum",
                step=0,
                stages=[],
                elapsed=perf_counter() - start,
                cap=cap,
            ),
        )
        vacuum = x
        x = opening(cfg.n, cfg.opening, cap)
        if cfg.dark:
            x = retract_support(x, cap)
        if ledger is not None and not ledger.propose(
            0.0, vacuum, cfg.opening, x, "opening", []
        ):
            raise ArithmeticError("opening exceeds certificate target")
        yield (
            cfg.opening,
            x,
            dict(
                kind="opening",
                step=0,
                stages=[],
                elapsed=perf_counter() - start,
                cap=cap,
            ),
        )
        t = cfg.opening
        step = 0
    else:
        if not cfg.assisted or ledger is not None:
            raise ValueError(
                "resumption requires memoryless assisted force and a practical run"
            )
        t, x, cap, step = resume
    previous = None
    retry = 1.0
    for end in sorted({a for a in grid if cfg.opening < a <= cfg.stop} | {cfg.stop}):
        while t < end:
            stages = []
            backup_previous = previous

            def velocity(state):
                nonlocal previous
                tick = perf_counter()
                if tick - start > cfg.budget:
                    raise TimeoutError("trajectory wall budget")
                source_cap = (
                    max(cfg.work, 4 ** (state.n // 2))
                    if cfg.full_source and state.n <= 8
                    else cfg.work
                )
                if cfg.full_source and state.n > 8:
                    raise ValueError(
                        "full source finite-chain control limited to 8 sites"
                    )
                rhs, diag = physical_source(state, source_cap)
                built = perf_counter()
                if cfg.assisted:
                    prior = cut(pair_action(state, coefficient(state, True)), cfg.work)
                else:
                    prior = previous
                predictor_end = perf_counter()
                minimum = None
                if cfg.sign_gate or cfg.positive_shift:
                    if state.n > 8:
                        raise ValueError(
                            "finite-spectrum method limited to eight sites"
                        )
                    a = matrix(state)
                    minimum = float(np.linalg.eigvalsh((a + a.conj().T) / 2)[0])
                # Exact finite-size spectral test on the current root only.
                shift = cfg.shift + (
                    max(0.0, -2 * minimum) if cfg.positive_shift else 0.0
                )
                positive = minimum is not None and 2 * minimum + shift > 1e-13
                f, info = solve_force(
                    state,
                    rhs,
                    cfg.arm,
                    work=cfg.work,
                    force_cap=cfg.work,
                    metric=cfg.metric,
                    maxiter=cfg.iterations,
                    rtol=cfg.rtol,
                    shift=shift,
                    positive=positive,
                    chart=cfg.chart,
                    prior=prior,
                    trust=cfg.trust if cfg.assisted else None,
                )
                previous = f
                stages.append(
                    dict(
                        **diag,
                        force=info,
                        source_seconds=built - tick,
                        predictor_seconds=predictor_end - built,
                        min_root_eigenvalue=minimum,
                        positive_gate=positive,
                        stage_seconds=perf_counter() - tick,
                    )
                )
                return f

            s = sqrt(t)
            ds = retry * min(
                cfg.mesh,
                sqrt(end) - s,
                cfg.relative * s,
                cfg.max_dt / (sqrt(t + cfg.max_dt) + s),
            )
            if cfg.split:
                from .pump_split import step as split_step

                raw = split_step(x, s, ds, cap, cfg.work, velocity, cfg.order)
            else:
                f = velocity(x)
                mid = normalize(tn.add(x, f, beta=ds * s), cap)
                fm = velocity(mid)
                if cfg.order == 2:
                    raw = tn.add(x, fm, beta=2 * ds * (s + ds / 2))
                else:
                    mid = normalize(tn.add(x, fm, beta=ds * (s + ds / 2)), cap)
                    fg = velocity(mid)
                    endpoint = normalize(tn.add(x, fg, beta=2 * ds * (s + ds / 2)), cap)
                    fl = velocity(endpoint)
                    final = tn.add(f, fl, alpha=s, beta=s + ds)
                    middle = tn.add(fm, fg)
                    combo = cut(
                        tn.add(final, middle, beta=2 * (s + ds / 2)),
                        max(cfg.work, 2 * cap),
                    )
                    raw = tn.add(x, combo, beta=ds / 3)
            candidate, trial_cap, loss = adaptive_retraction(raw, cfg, cap)
            trial_t = end if abs(sqrt(end) - s - ds) < 1e-13 else (s + ds) ** 2
            if ledger is not None and not ledger.propose(
                t, x, trial_t, candidate, "tdvp", stages
            ):
                previous = backup_previous
                retry *= 0.5
                if retry < 1 / 64:
                    raise ArithmeticError("certificate retry limit")
                continue
            retry = 1.0
            x, cap, t = candidate, trial_cap, trial_t
            step += 1
            yield (
                t,
                x,
                dict(
                    kind="tdvp",
                    step=step,
                    stages=stages,
                    elapsed=perf_counter() - start,
                    cap=cap,
                    retraction_loss_probe=loss,
                    physical_step=(s + ds) ** 2 - s * s,
                ),
            )
