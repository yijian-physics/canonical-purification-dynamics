"""Dense checks are confined to small-system regression tests."""

import numpy as np
import pytest

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo

from ..offcritical_siip.spin_score import dense_root
from .solver import SolverConfig
from .spin import Adapter


@pytest.mark.parametrize("gamma", [0.0, 1.0])
def test_force_is_restricted_sylvester(gamma):
    n = 3
    adapter = Adapter(n=n, gamma=gamma, metric="identity")
    x = matrix_to_mpo(dense_root(n, 0.1, gamma), n, 16)
    f, info = adapter.force(
        x, 0.1, 16, 32, SolverConfig(iterations=128, rtol=1e-10), None
    )
    X, F = matrix(x), matrix(f)
    from ..coherent_long_time import tdvp

    R = matrix(adapter.linear(tdvp.multiply(x, x)))
    assert np.linalg.norm(X @ F + F @ X - R) / np.linalg.norm(R) < 2e-8
    assert abs(np.vdot(X, F)) < 1e-10


def test_local_negative_probe_and_retraction():
    a = Adapter(n=3)
    x = a.initial()
    assert a.positivity(x)["negative"] < 1e-12
    assert a.positivity(a.scale(x, -1))["negative"] > 0.1
    y, discard = a.retract(a.scale(x, 2), 2)
    assert abs(a.norm(y) - 1) < 1e-12 and discard < 1e-12


def test_opening_and_channel_match_exact_short_clock():
    a = Adapter(n=3, gamma=1.0, window=3)
    x, _ = a.open(0.001, 16, 32)
    assert np.linalg.norm(matrix(x) - dense_root(3, 0.001, 1.0)) < 2e-12
    small = a.propagate(a.initial(), 0.1)
    from ..offcritical_siip.spin import local_channel

    np.testing.assert_allclose(matrix(small), local_channel(3, 0.1, 1.0), atol=2e-14)


def test_direct_source_matches_square_contraction():
    from ..coherent_long_time import tdvp
    from ..offcritical_siip import spin as physical
    from ..spcg_galerkin_scaling.projected_solver import Problem
    from .spin import projected_source

    for n in (3, 4):
        x = Adapter(n=n).open(0.01, 8, 16)[0]
        p = Problem(x, x, "none", 1e-12)
        for gamma in (0.0, 0.7):
            actual = projected_source(x, p.space, gamma)
            expected = p.space.encode(physical.generator(tdvp.multiply(x, x), gamma))
            assert np.linalg.norm(actual - expected) < 5e-13 * np.linalg.norm(expected)


def test_single_sweep_round_returns_actual_normalized_distance():
    from dataclasses import replace

    from factor_tdvp.tangent_solver import tn

    model = Adapter(n=4)
    x = model.open(0.02, 8, 16)[0]
    raw = model.add(model.propagate(x, 0.02), model.linear(x), 0.01)
    for cap in (2, 4, 8):
        y, error = model.retract(raw, cap)
        reference, old_error = replace(model, fast_round=False).retract(raw, cap)
        assert tn.distance(y, reference) < 2e-12
        actual = tn.distance(tn.scale(raw, 1 / tn.norm(raw)), y)
        assert abs(error - actual) < 2e-12
        assert abs(error - old_error) < 2e-12
