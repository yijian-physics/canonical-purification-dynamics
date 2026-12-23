"""Independent spatial replay of the signed particle/hole pump rotations."""

import numpy as np
import pytest

from factor_tdvp.tangent_solver import matrix, tn
from ..offcritical_siip.pump_study import dense_root
from ..pump_scaling.representation import score
from . import pump_gaussian as gaussian
from . import pump_mps as mps
from .pump_fock_test import fock_amplitude


@pytest.mark.parametrize("gamma", [0.0, 1.0])
@pytest.mark.parametrize("radius,padding", [(0, 0), (2, 0), (4, 2)])
def test_spatial_replay_matches_signed_fock_amplitude(gamma, radius, padding):
    n = 5
    state = mps.vacuum(n, 16)
    frame = gaussian.vacuum(n)
    for start, stop in ((0.0, 0.125), (0.125, 0.5)):
        config = (gamma, start, stop, radius, padding, 2)
        stats = mps.advance(state, *config)
        assert stats["gates"] == gaussian.advance(frame, *config)
        assert stats["discarded"] < 1e-21
        assert stats["norm_before"] == pytest.approx(1.0, abs=2e-13)
        actual = matrix(mps.ordinary(state))
        assert np.linalg.norm(actual - fock_amplitude(frame)) < 3e-12


def test_signed_score_against_independent_positive_root():
    n, gamma, t = 4, 1.0, 0.125
    state = mps.vacuum(n, 16)
    mps.advance(state, gamma, 0.0, t, n - 1, n, substeps=8)
    ordinary = mps.ordinary(state)
    error = np.linalg.norm(matrix(ordinary) - dense_root(n, t, gamma))
    assert error < 5e-5
    interval = score(ordinary, t, gamma, initial_bond=4, max_bond=16)
    assert interval["lower"] - 1e-12 <= error <= interval["upper"] + 1e-12


def test_capped_replay_and_parity_conversion_on_twelve_sites():
    state = mps.vacuum(12, 16)
    stats = mps.advance(state, 1.0, 0.0, 0.125, 5, 2)
    assert stats["bond"] == 16
    assert stats["discarded"] > 0
    assert stats["norm_before"] ** 2 + stats["discarded"] == pytest.approx(
        1.0, abs=1e-12
    )
    ordinary = mps.ordinary(state)
    assert ordinary.bond_dimension() <= 32
    assert tn.norm(ordinary) == pytest.approx(1.0, abs=1e-12)
    interval = score(ordinary, 0.125, 1.0, target=0.01, max_bond=32)
    assert interval["resolved"] and interval["upper"] < 0.01
