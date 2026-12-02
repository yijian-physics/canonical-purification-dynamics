"""Root-only MPO checkpoints with two-stage force and rank-opening dispatch."""
from dataclasses import dataclass

import numpy as np

from .davidson_mpo import davidson_step_mpo, davidson_witness_mpo


@dataclass(frozen=True)
class MPOCheckpoint:
    time: float
    root: object
    witness: object


def finite_chain_opening(model, *, rank_rtol=1e-12):
    """Adapt the shared small-chain rank detector and finite-channel witness update."""
    from .rank_opening import confirm_opening, opening_probe, opening_step

    def opening(checkpoint, rhs_mpo, dt, chi, stage, stage_time):
        start = stage_time == checkpoint.time
        probe = opening_probe(model, stage, dt=dt if start else dt/2, rank_rtol=rank_rtol)
        if not probe["trigger"]:
            return None
        confirmation = confirm_opening(model, checkpoint.root, dt, rank_rtol=rank_rtol)
        if not confirmation["confirmed"]:
            return None
        root, witness, audit = opening_step(model, checkpoint.root, checkpoint.witness, dt, chi,
                                            probe=probe if start else None, rank_rtol=rank_rtol)
        audit.update(detected_at="start" if start else "midpoint", confirmation=confirmation)
        return root, witness, audit
    return opening


class _OpeningDetected(Exception):
    def __init__(self, result):
        self.result = result


def _mpo_interval(checkpoint, rhs_mpo, dt, chi, opening, witness_tolerance, solve_step, fit_witness):
    if (not np.isfinite([checkpoint.time, dt, witness_tolerance]).all() or dt <= 0
            or witness_tolerance < 0 or int(chi) != chi or chi < 1):
        raise ValueError("Invalid checkpoint, time step, bond or witness tolerance")
    if checkpoint.root.n != checkpoint.witness.n:
        raise ValueError("Root and witness lengths differ")

    def probe(elapsed, stage):
        replacement = opening(checkpoint, rhs_mpo, dt, chi, stage, checkpoint.time + elapsed)
        if replacement is not None:
            raise _OpeningDetected(replacement)

    try:
        x, solves = solve_step(probe if opening is not None else None)
    except _OpeningDetected as transition:
        x, h, diagnostics = transition.result
        return MPOCheckpoint(checkpoint.time + dt, x, h), dict(status="opening", opening=diagnostics)
    if any(s["status"] != "converged" for s in solves):
        return checkpoint, dict(status="force_unresolved", force=solves)
    h, witness = fit_witness(x)
    return MPOCheckpoint(checkpoint.time + dt, x, h), dict(
        status="accepted", force=solves, witness=witness,
        positivity_within_tolerance=bool(witness["witness_distance"] <= witness_tolerance))


def davidson_interval(checkpoint, rhs_mpo, dt, chi, *, solver_options=None, witness_updates=4,
                      witness_tolerance=1e-5, opening=None):
    """Advance with the two Davidson force stages and an independent witness fit.

    An optional opening(checkpoint, rhs_mpo, dt, chi, stage_root, stage_time)
    callback may replace the whole interval from the original checkpoint.
    An unresolved smooth force retains the incoming checkpoint.
    """
    opts = solver_options or {}

    def solve(before):
        x, step = davidson_step_mpo(checkpoint.root, rhs_mpo, dt, chi, before_stage=before, **opts)
        return x, step["solves"]

    def fit(x):
        return davidson_witness_mpo(x, checkpoint.witness, chi, updates=witness_updates, **opts)

    return _mpo_interval(checkpoint, rhs_mpo, dt, chi, opening, witness_tolerance, solve, fit)


def projected_interval(checkpoint, rhs_mpo, dt, chi, *, rtol=1e-7, maxiter=100, witness_updates=3,
                       witness_tolerance=1e-5, opening=None):
    """Unpreconditioned MPO evolution with both projected equations and an optional event provider.

    The opening provider has the same signature as for davidson_interval.
    On a smooth segment the projected residual controls acceptance. Each
    force audit also records the residual outside the tangent space.
    """
    from .evolution import projected_midpoint
    from .projected import projected_witness

    def solve(before):
        return projected_midpoint(checkpoint.root, rhs_mpo, dt, chi, rtol=rtol, maxiter=maxiter,
                                  before_stage=before)

    def fit(x):
        return projected_witness(x, checkpoint.witness, chi, rtol=rtol, maxiter=maxiter,
                                 max_newton=witness_updates)

    return _mpo_interval(checkpoint, rhs_mpo, dt, chi, opening, witness_tolerance, solve, fit)
