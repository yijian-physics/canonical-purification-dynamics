"""Root-only two-site TDVP, with shared finite-chain rank-opening events."""
from dataclasses import dataclass

import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, mpo, tn
from cp_accuracy_refinement import hermitian_round
from .davidson import davidson_force, fit_witness, herm
from .projected import projected_force, projected_witness
from .method_a import method_a_step
from .rank_opening import confirm_opening, opening_probe, opening_step


def psd_root(a):
    """Principal root at density resolution; only for initialization and scoring."""
    values, vectors = np.linalg.eigh(herm(a))
    floor = 4 * np.finfo(float).eps * max(abs(values))
    if values[0] < -max(1e-12, floor):
        raise ValueError("Input to the finite-channel root has a negative eigenvalue")
    return (vectors * np.sqrt(np.where(values > floor, values, 0.))) @ vectors.conj().T


def retracted(x, chi, normalize=False):
    return hermitian_round(x, chi, normalize=normalize)


def projected_midpoint(x, rhs_mpo, dt, chi, *, rtol=1e-8, maxiter=80, on_stage=None, before_stage=None):
    """One MPO-only Method II step. rhs_mpo acts on a density MPO."""
    if not np.isfinite(dt) or dt <= 0 or not isinstance(chi, (int, np.integer)) or chi < 1:
        raise ValueError("expected a positive step and a positive integer state bond")

    def stage(elapsed, root):
        if before_stage is not None:
            before_stage(elapsed, root)
        # Exact products reduced to their available ranks before constructing
        # the local generator's larger MPO. No dense density is needed here.
        square = mpo.multiply(root, root)
        square = tn.compress(square, square.bond_dimension())[0]
        rhs = rhs_mpo(square)
        rhs = tn.compress(rhs, rhs.bond_dimension())[0]
        force, audit = projected_force(root, rhs, rtol=rtol, maxiter=maxiter)
        if on_stage is not None:
            on_stage(root, audit)
        return force, audit
    k1, a = stage(0., x)
    mid = retracted(tn.add(x, k1, beta=.5 * dt), chi, True)
    k2, b = stage(dt / 2, mid)
    out = retracted(tn.add(x, k2, beta=dt), chi, True)
    return out, [a, b]


def davidson_step(model, x, dt, chi, *, rtol, maxiter, precondition=True, before_stage=None):
    """Refine F at each midpoint stage from the Sylvester residual at that X."""
    def force(elapsed, root):
        if before_stage is not None:
            before_stage(elapsed, root)
        a = matrix(root)
        f, info = davidson_force(a, model.rhs(a @ a), rtol=rtol, maxiter=maxiter,
                                 precondition=precondition)
        return matrix_to_mpo(f, root.n), info

    def retract(raw):
        return retracted(raw, chi, True), {}

    out, stats = tn.midpoint_step(x, 0., dt, force, chi, retract=retract, mode="two")
    return out, [stats["force1"], stats["force2"]]


@dataclass(frozen=True)
class Settings:
    method: str
    chi: int
    rtol: float = 1e-7
    maxiter: int = 100
    witness_steps: int = 3
    precondition: bool = True

    def __post_init__(self):
        if self.method not in ("A", "I", "II") or not 0 < self.rtol < 1:
            raise ValueError("invalid method or relative tolerance")
        counts = (self.chi, self.maxiter, self.witness_steps)
        if any(not isinstance(k, (int, np.integer)) for k in counts):
            raise ValueError("bond and solver budgets must be integers")
        if min(self.chi, self.maxiter) < 1 or self.witness_steps < 0:
            raise ValueError("invalid bond or solver budget")


class _MidpointOpening(Exception):
    def __init__(self, probe):
        super().__init__("rank opening at trial midpoint")
        self.probe = probe


def advance_root(model, x, h, dt, cfg, *, bridge=True, on_projected_stage=None):
    """Advance one interval using its generator and the incoming root and witness.

    Pass the next interval's generator here for a piecewise channel. If a
    trial midpoint encounters opening, discard the trial and restart the
    interval from the original X. Only the event channel uses a finite action.
    """
    if not np.isfinite(dt) or dt <= 0 or model.n != x.n:
        raise ValueError("invalid interval or chain size")
    start_probe = opening_probe(model, x, dt=dt) if bridge else None

    confirmations = []
    def confirm(where, detected):
        # A midpoint is provisional. Test new support of the finite channel
        # from the actual incoming X, including the absolute resolution of
        # the channel action. A false alarm never supplies an endpoint.
        evidence = confirm_opening(model, x, dt)
        confirmations.append(dict(at=where, probe=detected, confirmation=evidence))
        return evidence["confirmed"]

    def event(where, detected):
        start_data = start_probe if where == "start" else None
        out, factor, audit = opening_step(model, x, h, dt, cfg.chi, probe=start_data)
        witness = dict(witness_distance=audit["witness_distance"])
        return out, factor, dict(solves=[], witness=witness, opening=audit,
                                 opening_checks=confirmations, detected_at=where,
                                 null_forcing=float(detected["null_forcing"]))

    if start_probe is not None and start_probe["trigger"] and confirm("start", start_probe):
        return event("start", start_probe)

    def check_midpoint(elapsed, stage):
        if elapsed == 0:
            return
        probe = opening_probe(model, stage, dt=dt / 2)
        if probe["trigger"] and confirm("midpoint", probe):
            raise _MidpointOpening(probe)

    check = check_midpoint if bridge else None
    try:
        if cfg.method == "A":
            out, solves = method_a_step(model, x, dt, cfg.chi, rtol=cfg.rtol,
                                         maxiter=cfg.maxiter, on_stage=check)
        elif cfg.method == "I":
            out, solves = davidson_step(model, x, dt, cfg.chi, rtol=cfg.rtol,
                                        maxiter=cfg.maxiter, precondition=cfg.precondition,
                                        before_stage=check)
        else:
            out, solves = projected_midpoint(x, model.mpo_rhs, dt, cfg.chi, rtol=cfg.rtol,
                                             maxiter=cfg.maxiter, on_stage=on_projected_stage,
                                             before_stage=check)
    except _MidpointOpening as trigger:
        return event("midpoint", trigger.probe)

    witness = {}
    if cfg.method == "I":
        def factor_retraction(a):
            return matrix(retracted(matrix_to_mpo(a, x.n), cfg.chi))
        hd, witness = fit_witness(matrix(out), matrix(h), factor_retraction, rtol=cfg.rtol,
                                  maxiter=cfg.maxiter, updates=cfg.witness_steps,
                                  precondition=cfg.precondition)
        h = matrix_to_mpo(hd, x.n)
    elif cfg.method == "II":
        h, witness = projected_witness(out, h, cfg.chi, rtol=cfg.rtol, maxiter=cfg.maxiter,
                                       max_newton=cfg.witness_steps)
    return out, h, dict(solves=solves, witness=witness, opening_checks=confirmations)


def initial_pair(model, cfg):
    root = psd_root(model.initial_density)
    x = retracted(matrix_to_mpo(root, model.n), cfg.chi, True)
    h = retracted(matrix_to_mpo(psd_root(root), model.n), cfg.chi) if cfg.method != "A" else None
    return x, h


def evolve(model, times, settings, on_step=None, *, bridge=True):
    """Start from model.initial_density at zero and carry only X and H.

    A positive first grid time requests an initial preparation interval with
    the same opening rule. Finite inexact smooth steps retain all solve flags.
    """
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or times[0] < 0 or np.any(np.diff(times) <= 0)):
        raise ValueError("provide a finite, increasing grid with at least two times")
    x, h = initial_pair(model, settings)
    preparation = None
    if times[0] > 0:
        x, h, preparation = advance_root(model, x, h, times[0], settings, bridge=bridge)
        preparation["time"] = float(times[0])
    history = []
    for j, dt in enumerate(np.diff(times)):
        x, h, info = advance_root(model, x, h, dt, settings, bridge=bridge)
        info["time"] = float(times[j + 1])
        if j == 0 and preparation is not None:
            info["preparation"] = preparation
        history.append(info)
        if on_step is not None:
            on_step(x, info)
    return x, history
