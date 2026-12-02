"""Independent finite-ring checks of the scalable production and outward checker."""

from fractions import Fraction
from dataclasses import replace

import numpy as np
import pytest

from ..root_only_certified import ring_tt as tt
from ..root_only_certified.ring_observer import vector
from ..root_only_certified.ring_solver import Frame
from ..spcg_galerkin_scaling.ring_reference import references
from ..swssb import swssb_generator
from . import ring, ring_rational as rr
from .ring_channel import generator, apply, relative_root
from .ring_certificate import local_bound
from .ring_fused import rhs as fused_rhs, symmetric_square


@pytest.mark.parametrize("alpha", [0.15, 0.44, 0.8, 1.0])
def test_generator_with_both_ring_wraps(alpha):
    n = 6
    c = ring.Config(n=n, alpha=alpha, cap=4, work=12)
    x, _, _ = ring.step(tt.uniform(n), None, 0.13, c)
    g = swssb_generator(n, alpha)
    np.testing.assert_allclose(
        vector(apply(generator(n, alpha), x)), g @ vector(x), atol=2e-15
    )
    assert generator(40, alpha).bond <= 22
    exact = rr.gen_action(rr.physical_generator(n, alpha), rr.rationalize(x))
    # Real, independently computed quadratic form on a nonsymmetric state.
    assert float(rr.dot(exact, rr.rationalize(x))) == pytest.approx(
        vector(x) @ (g @ vector(x)), abs=2e-14
    )


def test_native_force_is_project_first():
    c = ring.Config(n=7, cap=4, work=64, rtol=1e-13, iterations=120)
    x, _, _ = ring.step(tt.uniform(c.n), None, 0.12, c)
    B = Frame(x)
    basis = np.stack([vector(B.decode(e)) for e in np.eye(B.dimension)], axis=1)
    a = vector(x)
    rhs = swssb_generator(c.n, c.alpha) @ (a * a)
    got, _ = ring.velocity(x, None, c)
    want = basis @ np.linalg.solve(2 * basis.T @ (a[:, None] * basis), basis.T @ rhs)
    want -= a * (a @ want)
    np.testing.assert_allclose(vector(got), want, atol=2e-11)
    ambient = np.divide(rhs, 2 * a, out=np.zeros_like(a), where=a > 0)
    wrong = basis @ (basis.T @ ambient)
    wrong -= a * (a @ wrong)
    assert np.linalg.norm(wrong - want) > 1e-7


def test_scaled_equation_remains_resolvable_at_large_n(monkeypatch):
    from .. import swssb

    def forbidden(*args, **kwargs):
        raise AssertionError("physical enumeration on production path")

    monkeypatch.setattr(swssb, "_ring_orbits", forbidden)
    monkeypatch.setattr(swssb, "swssb_generator", forbidden)
    c = ring.Config(n=96, cap=2, work=4, iterations=2)
    x = tt.uniform(c.n)
    f, r = ring.velocity(x, None, c)
    assert r["dimension"] < 8 * c.n and r["matvecs"] >= 1
    assert tt.stable_norm(f) > 1.0
    # The action of the unscaled source on a normalized state is exponentially small.
    assert r["range_lower"] == pytest.approx(1.0, abs=1e-11)


def test_signed_proof_detects_equal_square_flip():
    x = tt.uniform(5)
    y = tt.scale(x, -1.0)
    q = rr.rationalize(y)
    assert rr.minimum(q) < 0
    h = Fraction(1, 100)
    u, neg = rr.local(x, y, h, 1.0, work=4, order=1)
    assert float(u + 2 * neg) >= 1.999999999999
    b = local_bound(x, y, float(h), 1.0, 4, order=2)
    assert b["local"] + 2 * b["negative_upper"] >= 1.99999999999


def test_outward_bounds_all_endpoints_and_rejection_is_transactional():
    c = ring.Config(
        n=4,
        order=2,
        cap=4,
        work=6,
        T=0.008,
        h=0.004,
        certificate_order=2,
        certificate_work=4,
        arithmetic="outward",
        target=0.01,
    )
    points = list(ring.evolve(c))
    assert points[-1][0] == c.T
    ref = references(c.n, c.alpha, "uniform", [p[0] for p in points])
    for (_, x, r), p in zip(points, ref):
        assert (
            np.linalg.norm(vector(x) - np.sqrt(np.maximum(p, 0)))
            <= float(r["outward_decimal"]) + 2e-14
        )
    bad = list(ring.evolve(replace(c, target=1e-11, retries=0)))
    assert bad[-1][2]["stopped"] and not bad[-1][2]["accepted"]
    assert bad[0][1] is bad[-1][1] and bad[-1][0] == 0.0


def test_fused_projection_and_symmetric_square_on_same_restricted_root():
    n = 8
    cfg = ring.Config(n=n, cap=8, work=10)
    x, _, _ = ring.step(tt.uniform(n), None, 0.19, cfg)
    b, r, _ = fused_rhs(Frame(x), x, cfg.alpha, cfg.work)
    np.testing.assert_allclose(
        vector(symmetric_square(x)), vector(relative_root(x)) * vector(x), atol=2e-14
    )
    full = swssb_generator(n, cfg.alpha) @ (2 ** ((n - 1) / 2) * vector(x) ** 2)
    f = Frame(x)
    basis = np.stack([vector(f.decode(e)) for e in np.eye(f.dimension)], axis=1)
    assert np.linalg.norm(basis.T @ full - b) <= r + 3e-13
    assert symmetric_square(x).bond < tt.had(x, x).bond


def test_outward_analytic_stationary_channel_and_proposal_limit():
    x = tt.uniform(6)
    assert float(rr.initial_upper(x)) < 1e-13
    u, neg = rr.local(x, x, Fraction(1, 10), 1.0, 4, 2)
    assert float(u + 2 * neg) < 2e-13
    cfg = ring.Config(
        n=4, T=0.02, h=0.002, target=0.0, certificate_order=0, max_proposals=1
    )
    rows = list(ring.evolve(cfg))
    assert rows[-1][0] == cfg.h and rows[-1][2]["reason"] == "step_limit"


def test_continuous_bound_uses_true_clock_and_both_accepted_endpoints():
    c = ring.Config(n=4, T=0.005, h=0.005, target=0.2, continuous=True)
    points = list(ring.evolve(c))
    assert points[-1][0] == c.T
    start, finish = points[0][2], points[-1][2]
    expected = max(start["signed_upper"], finish["signed_upper"]) + np.sqrt(
        c.n * c.h / 2
    )
    assert finish["segment_upper"] == pytest.approx(expected)
    withheld = list(ring.evolve(replace(c, target=0.01, retries=0)))
    assert withheld[-1][0] == 0 and withheld[-1][2]["stopped"]


def test_outward_representation_sandwich_transfers_to_physical_schmidt_floor():
    from .ring_representation import bounds, coefficients, above

    matrix = np.diag([Fraction(1), Fraction(1), Fraction(1, 5), Fraction(0)]).astype(
        object
    )
    polynomial = coefficients(matrix)
    assert [
        above(polynomial, t) for t in (Fraction(0), Fraction(1, 5), Fraction(1))
    ] == [3, 2, 0]
    c = ring.Config(
        n=4,
        T=0.01,
        h=0.01,
        certificate_order=2,
        certificate_work=4,
        arithmetic="outward",
    )
    t, x, receipt = list(ring.evolve(c))[-1]
    result = bounds(x, 1, Fraction(receipt["outward_decimal"]))
    exact = np.sqrt(next(references(c.n, c.alpha, "uniform", [t])))
    floor = np.linalg.norm(
        np.linalg.svd(exact.reshape(2 ** result["cut"], -1), compute_uv=False)[1:]
    )
    assert float(result["lower_decimal"]) <= floor + 2e-13
    y, _ = tt.rounded(x, 1, normalize=True)
    assert np.linalg.norm(vector(y) - exact) <= float(result["upper_decimal"]) + 2e-13
