"""Sector geometry, empty events, and exact supported-channel controls."""

import numpy as np
import pytest

from .lift import PARITY, apply_rotations, event, rotations


@pytest.mark.parametrize("left,right", [(0, 0), (2, 1), (0, 3)])
def test_planes_map_conditional_square_roots_and_fix_complement(left, right):
    rng = np.random.default_rng(731)
    p = rng.uniform(size=(1 << left, 8, 1 << right))
    p[0, PARITY == 0, 0] = 0
    p /= p.sum()
    ch = event(0.30, 0.25)
    noisy = np.einsum("ji,lir->ljr", ch, p)
    u = rotations(p, ch, left, right)
    np.testing.assert_allclose(
        apply_rotations(np.sqrt(p).reshape(1, -1, 1), u, left, right).ravel(),
        np.sqrt(noisy).ravel(),
        atol=4e-16,
    )
    for b, matrix in enumerate(u):
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(8), atol=7e-16)
        assert np.max(abs(matrix[PARITY[:, None] != PARITY[None, :]])) == 0
        for q in (0, 1):
            mask = PARITY == q
            block = matrix[np.ix_(mask, mask)]
            assert np.linalg.det(block) == pytest.approx(1)
            # Each SO(4) block is a single-plane minimal rotation.
            assert np.linalg.matrix_rank(block - np.eye(4), tol=5e-14) <= 2
            if q == 0 and b == 0:
                np.testing.assert_array_equal(block, np.eye(4))


def test_conditionally_independent_exterior_is_recovered_exactly():
    rng = np.random.default_rng(809)
    p = rng.uniform(size=(2, 8, 2))
    p /= p.sum()
    env = rng.uniform(size=(2, 2, 2, 5))
    env /= env.sum(axis=-1, keepdims=True)
    joint = (
        p[..., None]
        * env[np.arange(2)[:, None, None], PARITY[None, :, None], np.arange(2)]
    )
    ch = event(0.8, 0.14)
    expected = np.sqrt(np.einsum("ji,lire->ljre", ch, joint))
    output = apply_rotations(
        np.sqrt(joint).reshape(1, 32, 5), rotations(p, ch, 1, 1), 1, 1
    )
    np.testing.assert_allclose(output.reshape(expected.shape), expected, atol=3e-16)


def test_zero_input_components_can_open_under_a_channel():
    p = np.zeros(8)
    p[2] = 1
    ch = event(0.15, 0.1)
    root = np.sqrt(ch @ p)
    assert np.count_nonzero(root) == 4
    np.testing.assert_allclose(rotations(p, ch, 0, 0)[0] @ p, root, atol=2e-16)
