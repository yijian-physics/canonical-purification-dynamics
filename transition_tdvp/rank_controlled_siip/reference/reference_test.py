"""Reference-only tests in the original physical tensor order."""

import numpy as np
import pytest
from ...adaptive_spatial_siip.crossing_reference import physical_prefix, matrix
from ...dynamical_markov.reference import physical
from . import basis, coupled, short, score, target, chain_distance
from .verify import historical


def test_two_split_roots_match_at_all_archived_clocks():
    rows = list(historical())
    assert len(rows) == 18 and all(r["passed"] for r in rows)


@pytest.mark.parametrize("n,t", [(5, 0.04), (7, 0.2), (7, 1.2)])
def test_physical_clock_and_partial_layer(n, t):
    u = 0.127
    pending = -0.5 * np.expm1(-2 * u)
    for done in (0, 1, n // 2 - 1):
        ref, r = target(n, t, done, pending)
        expected = physical_prefix(n, 0.5, t, done, u)
        assert np.linalg.norm(matrix(ref) - expected) < r + 2.0e-6
        if t <= 0.04:
            from ...scaling_adaptive_siip.prefix import reference

            assert np.linalg.norm(matrix(reference(n, t, done, pending)) - expected) < short.radius(
                n, t
            )


def test_horner_density_with_measured_truncation():
    t = 0.147
    cores, record = coupled.taylor(3, t, budget=1.0e-7, tol=2.0e-7)
    e = np.linalg.norm(matrix(basis.embed(cores)) - physical(7, 0.5, t))
    assert record["rounding"] > 0
    assert e <= record["tail"] + record["rounding"] + 1.0e-13


def test_gram_product_and_negative_root():
    rng = np.random.default_rng(72)
    compact = [
        rng.normal(size=s) + 1j * rng.normal(size=s) for s in ((1, 10, 2), (2, 10, 3), (3, 10, 1))
    ]
    z = matrix(basis.embed(compact))
    np.testing.assert_allclose(
        matrix(basis.embed(coupled.square(compact))), z @ z.conj().T, rtol=2.0e-12, atol=2.0e-11
    )
    y, r = target(7, 0.1)
    err, _ = score([-y[0], *y[1:]], 0.1)
    assert err > 1.999
    assert chain_distance(y, y) < 1.0e-12


def test_bounds_do_not_cover_wrong_protocol():
    with pytest.raises(ValueError):
        target(6, 0.04)
    with pytest.raises(ValueError):
        target(7, 0.04, done=3, partial=0.1)
    with pytest.raises(ValueError):
        target(7, -0.1)


def test_weighted_trace_bound_on_nonnormal_complex_difference():
    from . import sharper

    rng = np.random.default_rng(1045)

    def sample():
        return [
            rng.normal(size=s) + 1j * rng.normal(size=s)
            for s in ((1, 10, 3), (3, 10, 2), (2, 10, 1))
        ]

    x, y = sample(), sample()
    z = sharper.difference(x, y)
    actual = matrix(basis.embed(x)) - matrix(basis.embed(y))
    np.testing.assert_allclose(matrix(basis.embed(z)), actual, rtol=1.0e-11, atol=2.0e-12)
    assert np.linalg.norm(actual, ord="nuc") <= sharper.trace_upper(z) <= 8 * np.linalg.norm(actual)
