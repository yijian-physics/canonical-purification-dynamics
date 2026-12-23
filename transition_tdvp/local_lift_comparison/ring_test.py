"""Check the diagonal local fit, the periodic seam, and the continuous-time target."""

import numpy as np
import pytest

from ..swssb import swssb_generator
from . import core
from .ring import RingState, cyclic_order, event, fit, transform, unfold


def random_root(n):
    rng = np.random.default_rng(237)
    v = rng.normal(size=2**n)
    return v / np.linalg.norm(v)


@pytest.mark.parametrize("start", [1, 4, 5])
def test_periodic_gather_and_gate(start):
    n = 6
    x = RingState(n, 16)
    v = random_root(n)
    x.split(0, n, v.reshape(1, -1, 1))
    expected = cyclic_order(v, start, n).reshape(8, -1)
    np.testing.assert_allclose(
        x.marginal(start, 3), (expected**2).sum(axis=1), atol=5e-15
    )
    gate = np.linalg.qr(np.random.default_rng(17).normal(size=(8, 8)))[0]
    x.wrapped(gate, start, 3)
    expected = cyclic_order(gate @ expected, -start, n)
    np.testing.assert_allclose(x.dense(), expected, atol=2e-14)


def test_diagonal_fit_agrees_with_original_doubled_site_gate():
    p = random_root(4) ** 2
    q = transform(p, event(0.44, 0.2), 1, 3, 4)
    a, b = [unfold(np.sqrt(v), 1, 3, 4) for v in (p, q)]
    gate, displacement = fit(a, b, False)
    full = core.fit(np.diag(p), np.diag(q), 1, 3)
    diag = np.array(
        [
            int("".join("00" if x == "0" else "11" for x in f"{k:03b}"), 2)
            for k in range(8)
        ]
    )
    test = np.zeros((1, 64, 2))
    test[0, diag] = a
    np.testing.assert_allclose(full.act(test)[0, diag], gate @ a, atol=2e-12)
    np.testing.assert_allclose(np.linalg.norm(gate @ a - b), displacement, atol=1e-14)
    np.testing.assert_allclose(full.residual, displacement, atol=2e-12)
    all_rows = np.zeros((1, 64, 8))
    all_rows[0, diag] = np.eye(8)
    # The weakly regularized null-space extension is more sensitive to roundoff
    # than the two fitted columns. Compare its action on all diagonal rows too.
    np.testing.assert_allclose(full.act(all_rows)[0, diag], gate, atol=2e-5)


def test_local_event_generator_sums_to_swssb():
    n = 5
    p = random_root(n) ** 2
    actual = 0 * p
    small = 1e-6
    for j in range(n):
        v = cyclic_order(p, j, n)
        actual += cyclic_order(
            transform(v, (event(0.44, small) - np.eye(8)) / small, 0, 3, n), -j, n
        )
    np.testing.assert_allclose(actual, swssb_generator(n, 0.44) @ p, atol=1e-6)


def test_complement_bit_parity_fit_matches_full_channel():
    n = 6
    state = RingState(n, 16)
    p = state.dense() ** 2
    for j in (0, 3, 5):
        before = cyclic_order(p, j - 1, n)
        p = cyclic_order(transform(before, event(0.44, 0.125), 0, 3, n), 1 - j, n)
        state.update(j, 0.125, 0.44, n - 1, n - 1, True)
        np.testing.assert_allclose(state.dense(), np.sqrt(np.maximum(p, 0)), atol=2e-12)
