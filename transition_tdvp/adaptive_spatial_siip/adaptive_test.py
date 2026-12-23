"""Small independent controls for the spatial solver."""

from dataclasses import replace

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix
from ..compact_siip.adaptive import Policy, evolve, expose
from ..compact_siip.source import FactorizedSource
from ..compact_siip.real_action import RealAction
from ..compact_siip.tiles import Rails, Tiled, fits
from ..dynamical_markov.model import X, generator, terms
from ..dynamical_markov.reference import root
from ..general_offcritical.solver import solve
from ..unified_siip.solver import SolverConfig
from ..loss_siip.spin import supplied
from ..pump_scaling.kernels import make_space
from .accuracy_trials import holdout
from .crossing_reference import matrix as assemble
from .sources import check


def spd(n, seed=987):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2**n,) * 2) + 1j * rng.normal(size=(2**n,) * 2)
    a = np.eye(len(a)) + 0.25 * (a + a.conj().T) / np.linalg.norm(a)
    return a / np.linalg.norm(a)


def test_cold_solve_equals_coupled_correction():
    # Dense only here. Check the entire tangent Gram matrix and Jacobian.
    y = supplied(spd(3), 3, 4)
    z = make_space(y)
    a = Tiled(z, y)
    g = list(generator(3, *holdout(3)))
    b = a.source(Rails(g))
    basis = np.stack([matrix(z.decode(v)) for v in np.eye(z.dimension)])
    flat = basis.reshape(len(basis), -1)
    assert np.linalg.norm(flat.conj() @ flat.T - np.eye(z.dimension)) < 1.0e-11
    c = (matrix(y) @ basis + basis @ matrix(y)).reshape(flat.shape)
    metric = (flat.conj() @ c.T).real
    rng = np.random.default_rng(246)
    predictor = rng.normal(size=z.dimension)
    assert np.linalg.norm(a(predictor) - metric @ predictor) < 1.0e-11
    expected = predictor + np.linalg.solve(metric, b - metric @ predictor)
    v, log = solve(a, b, config=SolverConfig(iterations=100, rtol=1.0e-12))
    assert log["converged"]
    assert np.linalg.norm(v - expected) < 1.0e-10
    assert np.linalg.norm(v - np.linalg.solve(metric, b)) < 1.0e-10


@pytest.mark.parametrize("n", [3, 6, 7])
def test_source_on_another_state(n):
    y = supplied(spd(n), n, 4)
    w = supplied(spd(n, 876), n, 3)
    z = make_space(y)
    a = Tiled(z, y)
    g = list(generator(n, *holdout(n)))
    rails = Rails(g)
    f = FactorizedSource(g)
    for src in (y, w, y):
        assert np.linalg.norm(a.source(rails, src) - f(src, z)) < 1.0e-10
    v = np.random.default_rng(35).normal(size=z.dimension)
    assert np.linalg.norm(a(v) - RealAction(z, y)(v)) < 1.0e-10


def test_bounded_arms_and_spatial_path(monkeypatch):
    n = 10
    assert fits(n - 1) and all(not fits(j) for j in range(n, 1000))
    y = [np.diag([0.8, 0.6]).reshape(1, 4, 1)] * n

    def fail(*args, **kwargs):
        raise AssertionError("tile overrun")

    monkeypatch.setattr(Tiled, "__init__", fail)
    g = list(generator(n, *terms(n, 0.5)))
    states, s = evolve(y, [0.2, 0.2001], g)
    assert s["backend"] == "coupled" and s["forces"] >= 4
    assert s["status"] == "complete" and states[-1][0] == 0.2001
    states, s = evolve(y, [0.2, 0.2001], g, seconds=0.0)
    assert s["status"] == "budget" and len(states) == 1


@pytest.mark.parametrize("v,mode", [(0.0, "open+site"), (0.5, "open+coupled")])
def test_choice_and_monitor(v, mode):
    h, l = terms(5, v)
    states, s = evolve(None, [0.0, 0.001, 0.01, 0.06], generator(5, h, l), strings=(h, l))
    assert s["backend"] == mode and s["status"] == "complete"
    assert len(states) == s["steps"] + 1 == len(s["steps_log"]) + 1
    assert s["max_rank"] <= Policy().cap
    if v:
        assert s["probes"] > 0 and s["rank_growth"] > 0 and s["max_rank"] > 4
        assert s["pred_missing"] > 0 and s["corrected"] == s["forces"]
    else:
        assert s["corrected"] == 0 and s["predicted"] < 1.0e-5
    for _, y in states:
        a = assemble(y)
        assert abs(np.linalg.norm(a) - 1) < 1.0e-10
        assert np.linalg.norm(a - a.conj().T) < 1.0e-10


@pytest.mark.parametrize("implicit", [True, False])
def test_channel_on_a_full_rank_complex_root(implicit):
    y = spd(3)
    u = np.kron(X, np.eye(4))
    p = replace(Policy(), local=False, implicit=implicit)
    states, s = expose(supplied(y, 3, 4).tensors, {0: X}, 0.08, policy=p)
    assert s["backend"] == ("midpoint" if implicit else "coupled")
    assert states[-1][0] == 0.08 and s["forces"] > 0
    for t, x in states:
        d = -0.5 * np.expm1(-2 * t)
        expected = root((1 - d) * (y @ y) + d * (u @ y @ y @ u))
        assert np.linalg.norm(assemble(x) - expected) < 1.0e-5


def test_runner_identifiers():
    check()
