"""Original-size adapters and signed observers, outside the spatial solver."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from factor_tdvp.tangent_solver import mpo as tensor
from factor_tdvp.tangent_solver import tn
from scipy.linalg import expm

from ..coherent_long_time.pump_schmidt import _configurations, _connect
from ..compact_siip.spin import Adapter as ChannelOpening
from ..compact_siip.tensor import distance
from ..loss_siip import pump_study, ring, spin
from ..loss_siip.gaussian_study import gain, pair
from ..offcritical_siip.spin import local_channel
from ..pump_scaling.kernels import round_root
from ..pump_scaling.representation import independent_root
from ..swssb_unconditioned.reference import populations
from .transfer import dense_score, mpo, physical_generator, project_diagonal


@dataclass(frozen=True)
class Case:
    family: str
    n: int
    prep: str
    t0: float
    end: float
    gamma: float = 0.0
    cap: int = 0
    width: int = 0
    ref: int = 0

    def clocks(self):
        h = 0.25 if self.family == "SWSSB" else 0.125
        first = self.t0 if self.family == "pump" else 0.0
        grid = [self.t0] + [float(t) for t in np.arange(first + h, self.end + h / 2, h)]
        if self.prep == "polarized":
            grid.insert(1, 0.02)
        assert grid[-1] == self.end and np.all(np.diff(grid) > 0.0)
        return grid


def grid():
    cases = [Case("SWSSB", 16, p, 0.0, 1.0) for p in ("seeded", "pair", "edges", "iid")]
    cases += [Case("SWSSB", 16, "seeded", 0.0, 8.0)]
    for n in (8, 10):
        cases += [
            Case("S120", n, p, 0.01 if p == "polarized" else 0.0, 1.0)
            for p in ("biased", "pair", "polarized", "fair")
        ]
    cases += [Case("S120", 10, "polarized", 0.01, 8.0, g) for g in (0.0, 1.0)]
    for n, start, cap, width, _, _, ref in pump_study.CASES:
        cases.append(Case("pump", n, "thermal", start, start + 0.5, 0.0, cap, width, ref))
    cases += [
        Case("pump", 16, "thermal", 1.0, 1.5, 1.0, 24, 1, 96),
        Case("pump", 16, "pair", 0.0, 0.5, 0.0, 24, 1, 96),
    ]
    return cases


def export_pair(q, cap):
    """MPO of the supplied long-range pair or its offline finite-time observer.

    Use the parent Schmidt projection with arbitrary real orbitals. The square root of the
    sum of discarded weights gives a numerical signed reference radius.
    """
    n = len(q)
    values, orbitals = np.linalg.eigh(q)
    assert min(values) > -1.0e-12 and max(values) < 1.0 + 1.0e-12
    a, b = np.sqrt(values.clip(0, 1)), np.sqrt((1 - values).clip(0, 1))
    d, e = np.empty((2 * n, n)), np.empty((2 * n, n))
    d[::2], d[1::2] = (orbitals * b) @ orbitals.T, (orbitals * a) @ orbitals.T
    e[::2], e[1::2] = (orbitals * a) @ orbitals.T, -(orbitals * b) @ orbitals.T
    prev = np.empty((0, 0))
    prev_conf = np.empty((1, 0), bool)
    cores = []
    discarded = 0.0
    for stop in range(1, n + 1):
        if stop == n:
            modes, conf = d, np.ones((1, n), bool)
        else:
            sz = 2 * stop
            occ, empty = d[:sz], e[:sz]
            _, modes = np.linalg.eigh(occ @ occ.T)
            p = np.sum((modes.T @ occ) ** 2, axis=1)
            q = np.sum((modes.T @ empty) ** 2, axis=1)
            conf, tail = _configurations(p / (p + q), q / (p + q), cap)
            discarded += tail
        cores.append(_connect(prev, prev_conf, modes, conf, stop - 1))
        prev, prev_conf = modes, conf
    return mpo(cores), float(np.sqrt(discarded))


def scale_input(case):
    n = case.n
    prep = case.prep
    tick = perf_counter()
    if case.family == "SWSSB":
        state = ring.Adapter(n, 0.8, prep).initial()
    elif case.family == "S120":
        if prep == "polarized":
            channel = ChannelOpening(n, case.gamma)
            raw, _ = channel.open(case.t0, 8, 16)
            state = channel.retract(raw, 8)[0]
        else:
            state = spin.Adapter(n, prep, cap=8).initial()
    elif prep == "pair":
        raw, _ = export_pair(pair(n), case.cap)
        state = round_root(raw, case.cap, 1.0e-5)[0]
    else:
        state = pump_study.Pump(
            n=n, start=case.t0, gamma=case.gamma, cap=case.cap, width=case.width
        ).initial()
    prepare = perf_counter() - tick
    tick = perf_counter()
    if case.family == "SWSSB":
        y = [project_diagonal(a) for a in state.a]
    else:
        y = [a.copy() for a in state.tensors]
    conversion = perf_counter() - tick
    tick = perf_counter()
    g = physical_generator(case.family, n, case.gamma)
    return (
        y,
        case.clocks(),
        g,
        dict(
            prepare_s=prepare,
            conversion_s=conversion,
            generator_s=perf_counter() - tick,
            conversion_error=0.0,
            observer_s=0.0,
        ),
    )


def structural(y):
    x = mpo(y)
    return dict(norm_drift=abs(tn.norm(x) - 1.0), skew=distance(x, tensor.adjoint(x)))


def ring_scores(states, case):
    """Include off-diagonal leakage when scoring the diagonal physical reference."""
    n = case.n
    seed = 0.5 if case.prep == "iid" else case.prep
    p = populations(n, 0.8, [t for t, _ in states], seed)
    for (t, y), target in zip(states, p):
        data = structural(y)
        word = np.ones((1, 1))
        # Direct sum of nonnegative diagonal and off-diagonal norm components.
        # Tagging the first off-diagonal leg avoids subtracting two unit norms.
        diag, off = np.ones((1, 1)), np.zeros((1, 1))
        for a in y:
            k = a.shape[-1]
            d = a[:, ::3, :]
            word = (word @ d.reshape(len(a), -1)).reshape(-1, k)

            def layer(m, x):
                return x.reshape(-1, k).conj().T @ (m @ x.reshape(len(x), -1)).reshape(-1, k)

            off = layer(off, a) + layer(diag, a[:, 1:3, :])
            diag = layer(diag, d)
        word = word.ravel()
        missed = float(off.item().real)
        if missed < -1.0e-12:
            raise ArithmeticError("negative leakage")
        err = np.hypot(np.linalg.norm(word - np.sqrt(target)), np.sqrt(max(0.0, missed)))
        neg = np.linalg.norm(np.minimum(word.real, 0.0)) if missed < 1.0e-24 else ""
        yield dict(
            t=t, error=err, radius=0.0, negative=neg, leakage=np.sqrt(max(0.0, missed)), **data
        )


def scale_scores(case, states):
    n = case.n
    if case.family == "SWSSB":
        return list(ring_scores(states, case))
    rows = []
    for t, y in states:
        if case.family == "S120":
            if case.prep == "polarized":
                goal = spin.s120.root_entropy(local_channel(n, t, case.gamma))[0]
            else:
                goal = spin.reference(n, case.prep, t)
                spin.reference.cache_clear()
            row = dict(t=t, radius=0.0, **dense_score(y, goal))
        else:
            if case.prep == "pair":
                kernel = expm(-0.5 * t * gain(n))
                target, rad = export_pair(kernel @ pair(n) @ kernel, case.ref)
            else:
                target, info = independent_root(n, t, case.gamma, case.ref)
                rad = info["signed_export_upper"]
            row = dict(
                t=t, error=distance(mpo(y), target), radius=rad, negative="", **structural(y)
            )
        rows.append(row)
    return rows
