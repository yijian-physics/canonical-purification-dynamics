"""A polynomial signed-root telescope with refitted, positive Gaussian witnesses.

The root in the physical TDVP integrator can be any Hermitian MPO. Each accepted
endpoint fits a *new* positive Gaussian witness to its squared numerical root.
The previous witness is evolved only for a local, analytic defect measurement.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import sqrt
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import mpo, tn

from ..vacuum_spatial_tdvp.pump_spatial import bright, gain, moments_sweep
from .pump import gaussian_train, prepare, step


@dataclass(frozen=True)
class Gaussian:
    modes: np.ndarray
    p: np.ndarray  # positive square roots of the physical occupations
    q: np.ndarray  # positive square roots of the physical hole occupations

    empty_dark: bool = False

    @classmethod
    def vacuum(cls, n):
        return cls(np.eye(n), np.zeros(n), np.ones(n), True)

    def amplitudes(self):
        """Oriented paired Slater isometry blocks in the particle-hole convention."""
        return (self.modes * self.p) @ self.modes.T, (
            self.modes * self.q
        ) @ self.modes.T


def ladder(weights):
    """One creation operator in a normalized real orbital (Jordan-Wigner bond 2)."""
    n = len(weights)
    op = tn.MPS(n, max_bond=2)
    op.tensors = []
    for j, w in enumerate(weights):
        core = np.zeros((2, 4, 2))
        core[0, :, 0] = [1.0, 0.0, 0.0, -1.0]
        core[1, :, 1] = [1.0, 0.0, 0.0, 1.0]
        core[0, 2, 1] = w
        if j == 0:
            core = core[:1]
        if j == n - 1:
            core = core[:, :, -1:]
        op.tensors.append(core)
    return op


def fit(x):
    """Construct a physical positive witness solely from the numerical endpoint."""
    c, _ = moments_sweep(x)
    bright_modes = bright(x.n)
    _, u = np.linalg.eigh(bright_modes.T @ c @ bright_modes)
    u = bright_modes @ u
    occ = []
    holes = []
    for mode in u.T:
        d = ladder(mode)
        # Norms resolve rare particles and holes even when 1-<n> cancels.
        p = tn.norm(mpo.multiply(mpo.adjoint(d), x))
        q = tn.norm(mpo.multiply(d, x))
        scale = np.hypot(p, q)
        occ.append(p / scale)
        holes.append(q / scale)
    dark = (-1.0) ** np.arange(x.n) / sqrt(x.n)
    return Gaussian(
        np.column_stack((u, dark)), np.r_[occ, 0.0], np.r_[holes, 1.0], True
    )


@lru_cache(maxsize=16)
def bright_generator(n):
    b = bright(n)
    rates, u = np.linalg.eigh(b.T @ gain(n) @ b)
    return rates, b @ u


def propagate(g, h):
    """One finite gain channel on a Gaussian witness, in orthogonal bright modes."""
    n = len(g.p)
    rates, u = bright_generator(n)
    if not g.empty_dark:
        rates = np.r_[rates, 0.0]
        u = np.column_stack((u, (-1.0) ** np.arange(n) / sqrt(n)))
    exp = np.exp(-0.5 * h * rates)
    gain_root = np.sqrt(-np.expm1(-h * rates))
    a, b = g.amplitudes()
    occ = a @ u * exp
    hole = b @ u * exp
    c = occ.T @ occ + np.diag(gain_root**2)
    e = hole.T @ hole
    _, v = np.linalg.eigh(c - e)
    p = np.hypot(
        np.linalg.norm(occ @ v, axis=0), np.linalg.norm(gain_root[:, None] * v, axis=0)
    )
    q = np.linalg.norm(hole @ v, axis=0)
    norm = np.hypot(p, q)
    if g.empty_dark:
        return Gaussian(
            np.column_stack((u @ v, (-1.0) ** np.arange(n) / sqrt(n))),
            np.r_[p / norm, 0.0],
            np.r_[q / norm, 1.0],
            True,
        )
    return Gaussian(u @ v, p / norm, q / norm)


def signed_distance(a, b):
    """Frobenius distance of normalized positive Gaussian canonical roots.

    The overlap is the positive Slater determinant for their paired isometries.
    Off-diagonal particle-hole overlaps give sine principal angles accurately
    when the determinant is near one.
    """
    p, q = a.amplitudes()
    v, w = b.amplitudes()
    sine = np.minimum(1.0, np.linalg.svd(q @ v - p @ w, compute_uv=False))
    if np.max(sine) >= 1.0:
        return sqrt(2.0)
    return float(np.sqrt(-2 * np.expm1(0.5 * np.log1p(-sine * sine).sum())))


def schmidt_witness(g, cap):
    """Project the refitted positive root onto its leading physical cut Schmidt spaces.

    Computes adjacent Slater overlaps. The only configurations kept are the top
    cap, and all diagonalizations are of single-particle correlation matrices.
    """
    from ..coherent_long_time.pump_schmidt import _configurations, _connect

    p, q = g.amplitudes()
    n = len(g.p)
    occ = np.empty((2 * n, n))
    emp = np.empty_like(occ)
    occ[::2], occ[1::2] = p, q
    emp[::2], emp[1::2] = q, -p
    out = tn.MPS(n, max_bond=cap)
    previous_modes = np.empty((0, 0))
    previous_configs = np.empty((1, 0), dtype=bool)
    tail = 0.0
    for j in range(1, n + 1):
        if j == n:
            modes = occ
            configs = np.ones((1, n), dtype=bool)
        else:
            filled = occ[: 2 * j]
            empty = emp[: 2 * j]
            _, modes = np.linalg.eigh(filled @ filled.T)
            particles = np.sum((modes.T @ filled) ** 2, axis=1)
            holes = np.sum((modes.T @ empty) ** 2, axis=1)
            scale = particles + holes
            configs, loss = _configurations(particles / scale, holes / scale, cap)
            tail += loss
        out.tensors[j - 1] = _connect(
            previous_modes, previous_configs, modes, configs, j - 1
        )
        previous_modes, previous_configs = modes, configs
    out.center = n - 1
    return out, np.sqrt(tail)


def mismatch(x, g, cap, method="givens"):
    if method == "schmidt":
        witness, tail = schmidt_witness(g, cap)
        return tn.distance(x, witness), float(tail), 0
    if method != "givens":
        raise ValueError("unknown positive Gaussian witness contraction")
    witness, gates = gaussian_train(g.modes, g.p, g.q, cap)
    truncation = float(np.sqrt(witness.discarded_weights).sum())
    return tn.distance(x, witness), truncation, gates


@dataclass(frozen=True)
class Ledger:
    t: float
    witness: Gaussian
    increments: float = 0.0
    anchor_time: float = 0.0

    @classmethod
    def vacuum(cls, n):
        return cls(0.0, Gaussian.vacuum(n))

    def propose(self, t, x, work, anchor_span=0.0, method="givens"):
        """Pure trial on the already retracted x. Commit only its returned ledger."""
        if (
            t <= self.t
            or len(self.witness.p) != x.n
            or work < 1
            or anchor_span < 0
            or not np.isfinite(anchor_span)
        ):
            raise ValueError("invalid witness trial")
        started = perf_counter()
        forecast = propagate(self.witness, t - self.anchor_time)
        refresh = self.t == 0.0 or t - self.anchor_time >= anchor_span
        if refresh:
            next_witness = fit(x)
            local = signed_distance(next_witness, forecast)
            ledger = Ledger(t, next_witness, self.increments + local, t)
            comparator = next_witness
        else:
            local = 0.0
            ledger = Ledger(t, self.witness, self.increments, self.anchor_time)
            comparator = forecast
        elapsed_fit = perf_counter() - started
        discrepancy, tail, gates = mismatch(x, comparator, work, method)
        total = ledger.increments
        return ledger, {
            "witness_method": method,
            "witness_refreshed": refresh,
            "anchor_time": ledger.anchor_time,
            "signed_upper": total + discrepancy + tail,
            "cumulative_increment": total,
            "increment": local,
            "witness_distance": discrepancy,
            "witness_discard": tail,
            "gates": gates,
            "fit_and_channel_seconds": elapsed_fit,
            "certificate_seconds": perf_counter() - started,
        }


def guarded(
    c, times, target, witness_work=32, retries=4, anchor_span=0.0, method="givens"
):
    """Yield initial, accepted and rejected receipts. A refusal yields x=None."""
    times = sorted({float(t) for t in times})
    if not times or any(t < 0 or not np.isfinite(t) for t in times):
        raise ValueError("invalid physical grid")
    if witness_work < 1 or not np.isfinite(target) or target <= 0 or retries < 0:
        raise ValueError("invalid certificate settings")
    positive = [t for t in times if t > 0]
    x = tn.vacuum(c.n)
    ledger = Ledger.vacuum(c.n)
    consumed = 0.0
    yield 0.0, x, {"kind": "vacuum", "accepted": True, "signed_upper": 0.0}
    for end in positive:
        while ledger.t < end:
            t = ledger.t
            if t == 0:
                h = min(c.opening, end)
            else:
                s = sqrt(t)
                ds = min(
                    c.relative * s,
                    c.mesh,
                    sqrt(end) - s,
                    c.max_dt / (sqrt(t + c.max_dt) + s),
                )
                h = ds * (2 * s + ds)
            for attempt in range(retries + 1):
                tick = perf_counter()
                if consumed >= c.seconds:
                    raise TimeoutError("guarded pump budget")
                if t == 0:
                    candidate, record = prepare(c, h)
                    record.update(kind="opening", stages=[])
                else:
                    candidate, record = step(
                        c, t, x, h, deadline=tick + c.seconds - consumed
                    )
                next_t = end if abs(t + h - end) < 2e-14 * max(1.0, end) else t + h
                trial, bounds = ledger.propose(
                    next_t, candidate, witness_work, anchor_span, method
                )
                consumed += perf_counter() - tick
                accepted = bounds["signed_upper"] <= target
                record.update(
                    **bounds,
                    accepted=accepted,
                    trial_t=next_t,
                    trial_h=h,
                    before_ledger=ledger.increments,
                    evolution_seconds=consumed,
                )
                if accepted:
                    x, ledger = candidate, trial
                    yield next_t, x, record
                    break
                yield t, None, record
                if attempt == retries:
                    return
                h *= 0.5
