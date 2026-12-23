"""Independent checks for closure, tangent selection, pivot reuse and signed velocities."""

from dataclasses import replace
import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix, tn

from ..adaptive_spatial_siip.adaptive_test import spd
from ..adaptive_spatial_siip.crossing_reference import matrix as dense, physical_prefix
from ..adaptive_spatial_siip.diagnostic_metric import diagonal
from ..adaptive_spatial_siip.transfer import events, project_diagonal
from ..compact_siip import adaptive, scaling, defect
from ..compact_siip.subspace import Selected, CommutingAction, commuting
from ..compact_siip.source import FactorizedSource
from ..compact_siip.tiles import Tiled, Rails
from ..dynamical_markov.model import generator, terms
from ..loss_siip import ring
from ..loss_siip.spin import supplied
from ..pump_scaling.kernels import make_space, round_root
from .diagnose import transformed
from .prefix import reference, radius, GUARD


def rotated(n=6):
    rng = np.random.default_rng(7682)
    y = ring.Adapter(n, 0.8, "pair").initial()
    state = []
    gen = []
    for a, w in zip(y.a, events(n)):
        u = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]
        b = np.kron(u, u.conj())
        state.append(b @ project_diagonal(a))
        gen.append(np.einsum("ui,lior,vo->luvr", b, w, b.conj()))
    return round_root(adaptive.tt(state), 16, relative_tol=1e-12)[0], gen


@pytest.mark.parametrize("closed", [True, False])
def test_inferred_not_prescribed(closed):
    x, g = rotated()
    z = make_space(x)
    src = FactorizedSource(g)
    a = CommutingAction(z, commuting(x, src), 96_000_000)
    a.closed = closed
    v = np.random.default_rng(1798).normal(size=a.dimension)
    base = scaling.RealAction(z, x)
    assert a.dimension < z.dimension
    assert np.linalg.norm(a.lift(v)) == pytest.approx(np.linalg.norm(v), abs=2.0e-12)
    assert np.linalg.norm(a.lift(a.source()) - src(x, z)) < 2.0e-12
    assert np.linalg.norm(a.lift(a(v)) - base(a.lift(v))) < 2.0e-12
    # One inconsistent local generator leg must close off the reduced path.
    g[-1][0, 1, 0, 0] += 0.00001
    assert commuting(x, FactorizedSource(g)) is None


def test_full_trajectory_in_different_local_axes():
    x, g = rotated(10)
    times = [0.0, 0.004]
    a, log = scaling.evolve(x.tensors, times, g)
    b, base = adaptive.evolve(x.tensors, times, g)
    assert log["status"] == base["status"] == "complete"
    assert log["details"][0]["method"] == "local"
    assert tn.distance(adaptive.tt(a[-1][1]), adaptive.tt(b[-1][1])) < 2.0e-7


@pytest.mark.parametrize("n", [4, 5, 6])
def test_cached_arms(n):
    y = supplied(spd(n), n, 9)
    z = make_space(y)
    x = Tiled(z, y)
    a = scaling.Tiled(z, y)
    v = np.random.default_rng(1).normal(size=z.dimension)
    assert len(a.blocks) == 3
    assert np.linalg.norm(a(v) - x(v)) < 5.0e-11
    g = Rails(list(generator(n, *terms(n, 0.5))))
    assert np.linalg.norm(x.source(g) - a.source(g)) < 1.0e-11


def test_direct_projected_and_signed_velocity():
    x = supplied(spd(3), 3, 4)
    z = make_space(x)
    a = scaling.Tiled(z, x)
    gen = list(generator(3, *terms(3, 0.5)))
    b = a.source(Rails(gen))
    basis = np.stack([matrix(z.decode(v)) for v in np.eye(z.dimension)])
    op = (matrix(x) @ basis + basis @ matrix(x)).reshape(z.dimension, -1)
    k = (basis.reshape(z.dimension, -1).conj() @ op.T).real
    expected = np.linalg.solve(k, b)
    for scale in (1.0, 1 / np.sqrt(diagonal(z, x))):
        v, log = transformed(a, b, scale, 120, 1.0e-12)
        assert np.linalg.norm(v - expected) < 1.0e-10 and log["unscaled"] < 2.0e-12
    r = scaling.Runner(scaling.Policy(rtol=1.0e-12), None)
    r.tiles = True
    r.source = Rails(gen)
    vel = r.force(x)
    radial = z.encode(x)
    expected -= radial * (expected @ radial)
    assert np.linalg.norm(matrix(vel) - matrix(z.decode(expected))) < 1.0e-10
    assert defect.physical(x.tensors, vel.tensors, gen)["full"] < 1.0e-10


def test_indefinite_singular_congruence():
    k = np.diag([0.0, -1.0, 2.0, 3.0])
    b = np.array([0.0, 1.0, 2.0, -3.0])
    v, log = transformed(lambda q: k @ q, b, np.array([2.0, 1.0, 0.5, 0.2]), tol=1.0e-12)
    assert np.linalg.norm(v - np.linalg.pinv(k) @ b) < 1.0e-12
    assert log["unscaled"] < 1.0e-12
    with pytest.raises(ValueError):
        transformed(lambda q: k @ q, b, 0.0)


def test_retained_space_and_innovation_complement():
    x = supplied(spd(5), 5, 3)
    z = make_space(x)
    rng = np.random.default_rng(193)
    a = Selected(z.frame, rng.normal(size=z.dimension), 0.75)
    v = rng.normal(size=a.dimension)
    assert a.dimension < z.dimension
    assert np.linalg.norm(a.read(a.lift(v)) - v) < 1.0e-11
    assert np.linalg.norm(a.lift(a.read(z.encode(x))) - z.encode(x)) < 1.0e-11
    w = rng.normal(size=z.dimension)
    kept, _, _ = defect.split(z.frame, w - a.lift(a.read(w)))
    assert kept < 1.0e-6


def test_rejection_and_rank_choice():
    g = list(generator(5, *terms(5, 0.5)))
    y = supplied(spd(5), 5, 5)
    p = replace(scaling.Policy(), select=1.0, rtol=1.0e-9)
    states, log = scaling.evolve(y.tensors, [0.0, 0.002], g, policy=p)
    assert log["status"] == "complete" and states[-1][0] == 0.002
    assert log["fallbacks"] > 0 and log["details"][1]["mismatch"] > p.rtol
    assert log["work_rank"] <= log["potential_rank"]
    _, stop = scaling.evolve(None, [0.0, 0.001, 0.01], g, strings=terms(5, 0.5), seconds=0.0)
    assert stop["status"] == "budget"


def test_observer_partial_prefix():
    n, t, k, u = 5, 0.012, 1, 0.0022
    p = -0.5 * np.expm1(-2 * u)
    assert (
        np.linalg.norm(dense(reference(n, t, k, p)) - physical_prefix(n, 0.5, t, k, u))
        < radius(n, t) + GUARD
    )
