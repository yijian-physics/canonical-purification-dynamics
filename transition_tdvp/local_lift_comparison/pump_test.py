"""Dense independent checks of fermionic gain and the native regional data."""

import numpy as np
import pytest
from scipy.linalg import expm

from .pump import (
    CREATE,
    Z,
    Jump,
    WindowCaches,
    apply_channel,
    gaussian_density,
    kraus,
    schedule,
)


def creation(n, at):
    op = np.array([[1.0]])
    for j in range(n):
        op = np.kron(op, Z if j < at else CREATE if j == at else np.eye(2))
    return op


def reduce_region(rho, n, start, width):
    d, e, f = 2**start, 2**width, 2 ** (n - start - width)
    return np.einsum("abcadc->bd", rho.reshape(d, e, f, d, e, f))


@pytest.mark.parametrize("width", [1, 2])
def test_jw_window_gain_matches_unrestricted_fock_lindblad(width):
    n = 4
    rng = np.random.default_rng(80 + width)
    state = rng.normal(size=(16, 3)) + 1j * rng.normal(size=(16, 3))
    rho = state @ state.conj().T
    rho /= np.trace(rho)
    jump = Jump(2, width, 1.7 if width == 1 else 2.0)
    op = sum(creation(n, j) for j in range(2, 2 + width)) * np.sqrt(jump.rate / width)
    loss = op.T @ op
    gen = np.kron(op, op) - 0.5 * (
        np.kron(loss, np.eye(16)) + np.kron(np.eye(16), loss)
    )
    expected = (expm(0.14 * gen) @ rho.ravel()).reshape(16, 16)
    before = reduce_region(rho, n, 1, 3)
    out = apply_channel(before, 1, jump, 0.14)
    np.testing.assert_allclose(out, reduce_region(expected, n, 1, 3), atol=2e-15)
    k0, k1 = kraus(width, jump.rate, 0.14)
    np.testing.assert_allclose(k0.T @ k0 + k1.T @ k1, np.eye(2**width), atol=3e-15)


def test_gain_layer_orders_have_identical_physical_endpoints():
    # Each complete layer of uniform onsite gain rescales the hole covariance
    # by a scalar. Reordering changes the input to a lift within a sweep.
    n = 4
    assert schedule(n, 1.0) == schedule(n, 1.0, "bonds-first")
    assert schedule(n, 0.0) == schedule(n, 0.0, "sites-first")
    with pytest.raises(ValueError):
        schedule(n, 1.0, "unknown")
    endpoints = []
    for order, first_width in (("bonds-first", 2), ("sites-first", 1)):
        events = schedule(n, 1.0, order)
        assert events[0][0].width == first_width
        assert events == events[::-1]
        assert len(events) == 2 * (2 * n - 1) - 1
        exposure = {}
        rho = np.zeros((2**n, 2**n))
        rho[0, 0] = 1
        for jump, frac in events:
            exposure[jump] = exposure.get(jump, 0.0) + frac
            rho = apply_channel(rho, 0, jump, 0.12 * frac)
        assert len(exposure) == 2 * n - 1
        assert set(exposure.values()) == {1.0}
        endpoints.append(rho)
    np.testing.assert_allclose(*endpoints, rtol=0, atol=3e-15)


@pytest.mark.parametrize("order", ["bonds-first", "sites-first"])
def test_buffered_hole_cache_matches_dense_independent_channel(order):
    n = 4
    events = schedule(n, 1.0, order)
    cache = WindowCaches(n, events, 2, 3, 1)
    rho = np.zeros((16, 16))
    rho[0, 0] = 1.0
    for jump, frac in events:
        cache.advance(jump, 0.12 * frac)
        rho = apply_channel(rho, 0, jump, 0.12 * frac)
        for key in cache.regions:
            np.testing.assert_allclose(
                cache.density(*key), reduce_region(rho, n, *key), atol=3e-15
            )
    np.testing.assert_allclose(
        gaussian_density(np.eye(3)), np.diag([1.0, 0, 0, 0, 0, 0, 0, 0])
    )


def test_window_caches_stay_local():
    events = schedule(16, 1.0)
    cache = WindowCaches(16, events, 2, 4, 1)
    assert max(q.shape[0] for _, q in cache.regions.values()) == 6
