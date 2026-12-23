"""Compare the right-to-left sweep to ordinary paired-spin operations."""

import numpy as np
import pytest
from scipy.linalg import expm

from ..offcritical_siip.pump_study import dense_root
from .pump_fock_test import fock_amplitude, reference_frame
from .pump_sweep import gate, prepare
from .pump_test import creation


def _angles(k, gamma, t):
    # Diagonalize the physical jump Gram matrix independently of the sweep.
    bonds = np.eye(k)[:-1] + np.eye(k)[1:]
    rates, modes = np.linalg.eigh(bonds.T @ bonds)
    rates[0] = 0.0
    exposure = (gamma + rates) * t
    angles = np.arctan2(np.sqrt(-np.expm1(-exposure)), np.exp(-0.5 * exposure))
    return (modes * angles) @ modes.T


def _spin_turn(theta):
    """Exponentiate the local pair generator with no exterior parity string."""
    k = len(theta)
    creators = [creation(k, i) for i in range(k)]
    gain = sum(
        theta[i, j] * np.kron(a, b)
        for i, a in enumerate(creators)
        for j, b in enumerate(creators)
    )
    return expm(gain - gain.T)


@pytest.mark.parametrize("gamma", [0.0, 1.0])
@pytest.mark.parametrize("width", [1, 2, 3])
def test_truncated_sweep_uses_only_paired_spins_in_window(gamma, width):
    n, t = 5, 0.75
    state = np.zeros((2,) * (2 * n))
    state.flat[0] = 1.0
    for i in range(n - 1, -1, -1):
        k = min(width, n - i)
        turn = _spin_turn(_angles(k, gamma, t))
        if k > 1:
            undo = np.zeros((k, k))
            undo[1:, 1:] = -_angles(k - 1, gamma, t)
            turn = turn @ _spin_turn(undo)
        # Reorder ordinary tensor axes, with no fermionic swaps or rephasing.
        active = [*range(i, i + k), *range(n + i, n + i + k)]
        axes = active + [j for j in range(2 * n) if j not in active]
        block = state.transpose(axes).reshape(4**k, -1)
        state = (turn @ block).reshape(state.shape).transpose(np.argsort(axes))
    observed = fock_amplitude(prepare(n, gamma, t, width))
    np.testing.assert_allclose(
        observed, state.reshape(observed.shape), atol=1e-14, rtol=0
    )


@pytest.mark.parametrize("gamma", [0.0, 1.0])
def test_full_width_telescopes_to_the_canonical_root(gamma):
    n = 5
    for t in (0.0, 1e-12, 0.125, 8.0):
        frame = prepare(n, gamma, t, n)
        np.testing.assert_allclose(
            frame, reference_frame(n, t, gamma), atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(
            fock_amplitude(frame), dense_root(n, t, gamma), atol=2e-14, rtol=0
        )


def test_sweep_preserves_orientation_and_checks_controls():
    for k in (1, 2, 7):
        turn = gate(k, 1.0, 1.25)
        np.testing.assert_allclose(turn.T @ turn, np.eye(2 * k), atol=5e-15, rtol=0)
        assert np.linalg.det(turn) == pytest.approx(1.0, abs=2e-14)
    for args in ((0, 0, 1), (2, -1, 1), (2, 0, np.nan), (2, 0, -1)):
        with pytest.raises(ValueError):
            gate(*args)
    with pytest.raises(ValueError):
        prepare(8, 1.0, 1.0, 0)
