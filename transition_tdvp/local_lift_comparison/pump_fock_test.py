"""Small Fock-space checks of the oriented particle/hole lift of the gain pump."""

from itertools import combinations

import numpy as np
import pytest
from scipy.linalg import expm

from ..offcritical_siip.pump_study import dense_root


def fock_amplitude(frame):
    """Expand in the ordinary physical / reference basis, site 0 most significant."""
    n = frame.shape[1]
    amplitude = np.zeros((2**n, 2**n))
    for k in range(n + 1):
        sets = list(combinations(range(n), k))
        ids = [sum(1 << (n - 1 - i) for i in sites) for sites in sets]
        for a, i in zip(sets, ids):
            for b, j in zip(sets, ids):
                rows = list(range(n, 2 * n))
                for slot, particle in zip(b, a):
                    rows[slot] = particle
                # Sorting these rows again would lose the fermion signs.
                amplitude[i, j] = np.linalg.det(frame[rows])
    return amplitude


def reference_frame(n, t, gamma):
    """Diagonalize the bond jump matrix directly, retaining its exact null mode."""
    bonds = np.eye(n)[:-1] + np.eye(n)[1:]
    _, singular, vh = np.linalg.svd(bonds, full_matrices=True)
    exposure = t * (np.r_[singular**2, 0.0] + gamma)
    particles = np.sqrt(-np.expm1(-exposure))
    holes = np.exp(-exposure / 2)
    return np.vstack(((vh.T * particles) @ vh, (vh.T * holes) @ vh))


@pytest.mark.parametrize("gamma", [0.0, 1.0])
def test_replacement_minors_reproduce_positive_root(gamma):
    for t in (0.0, 0.125, 2.0):
        frame = reference_frame(5, t, gamma)
        np.testing.assert_allclose(
            fock_amplitude(frame), dense_root(5, t, gamma), atol=5e-15, rtol=0
        )


@pytest.mark.parametrize("i,j", [(1, 1), (0, 2), (2, 1)])
def test_particle_hole_rotation_has_jordan_wigner_signs(i, j):
    n, angle = 3, 0.37
    frame, _ = np.linalg.qr(np.random.default_rng(243).normal(size=(2 * n, n)))
    rotated = frame.copy()
    c, s = np.cos(angle), np.sin(angle)
    rotated[[i, n + j]] = np.array([[c, s], [-s, c]]) @ frame[[i, n + j]]

    def create(site):
        parity = np.diag([1.0, -1.0])
        op = np.array([[0.0, 0.0], [1.0, 0.0]])
        for _ in range(site):
            op = np.kron(parity, op)
        return np.kron(op, np.eye(2 ** (n - 1 - site)))

    pair = np.kron(create(i), create(j))
    gate = expm(angle * (pair - pair.T))
    expected = gate @ fock_amplitude(frame).ravel()
    np.testing.assert_allclose(fock_amplitude(rotated).ravel(), expected, atol=2e-15)
    if i == j == 1:
        # Same central 00 -> 11, but the unequal left occupations reverse the sign.
        assert gate[0b010010, 0b000000] == pytest.approx(s)
        assert gate[0b110011, 0b100001] == pytest.approx(-s)


def test_interleaved_particle_hole_order_requires_a_parity_rephasing():
    n = 4
    frame, _ = np.linalg.qr(np.random.default_rng(2026).normal(size=(2 * n, n)))
    ordinary = fock_amplitude(frame)
    for rows in combinations(range(2 * n), n):
        # Occupied modes in the order P0, H0, P1, H1, ...
        a = np.array([2 * j in rows for j in range(n)], int)
        b = np.array([2 * j + 1 not in rows for j in range(n)], int)
        weights = 1 << np.arange(n - 1, -1, -1)
        indices = [k // 2 + n * (k % 2) for k in rows]
        interleaved = np.linalg.det(frame[indices])
        holes_before = np.cumsum(1 - b) - (1 - b)
        sign = (-1) ** int((a + b) @ holes_before)
        assert ordinary[a @ weights, b @ weights] == pytest.approx(
            sign * interleaved, abs=3e-15
        )


def test_signed_error_matches_fock_norm_including_orientation():
    from .pump_gaussian import signed_error

    n = 4
    rng = np.random.default_rng(418)
    target = reference_frame(n, 0.125, 1.0)
    root = fock_amplitude(target)
    reflected = target.copy()
    reflected[:, 0] *= -1
    np.testing.assert_allclose(fock_amplitude(reflected), -root, atol=2e-15)
    for frame in [reflected] + [
        np.linalg.qr(rng.normal(size=(2 * n, n)))[0] for _ in range(6)
    ]:
        amplitude = fock_amplitude(frame)
        overlap = np.vdot(root, amplitude)
        assert np.linalg.det(target.T @ frame) == pytest.approx(overlap, abs=3e-15)
        expected = np.linalg.norm(amplitude - root)
        assert signed_error(frame, target) == pytest.approx(expected, abs=5e-14)


@pytest.mark.parametrize("gamma", [0.0, 1.0])
def test_full_range_lift_from_vacuum_against_dense_root(gamma):
    from .pump_gaussian import advance, signed_error

    n, t = 4, 0.125
    frame = np.vstack((np.zeros((n, n)), np.eye(n)))
    advance(frame, gamma, 0.0, t, radius=n - 1, padding=n, substeps=128)
    np.testing.assert_allclose(frame.T @ frame, np.eye(n), atol=5e-13, rtol=0)
    error = np.linalg.norm(fock_amplitude(frame) - dense_root(n, t, gamma))
    assert error < 1e-5
    observed = signed_error(frame, reference_frame(n, t, gamma))
    assert observed == pytest.approx(error, abs=1e-10)
