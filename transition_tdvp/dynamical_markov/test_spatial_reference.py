"""Cross-check every bath prefix with physical-basis densities."""

import numpy as np
import pytest

from .reference import TC, physical, root, root_mpo
from .spatial_reference import chain_distance, chain_overlap, prefix_root


def _dense(cores):
    block = cores[0]
    for core in cores[1:]:
        block = np.tensordot(block, core, axes=(-1, 0))
    n = len(cores)
    order = list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2))
    return block.reshape((2,) * (2 * n)).transpose(order).reshape(2**n, 2**n)


@pytest.mark.parametrize("n", [5, 7])
@pytest.mark.parametrize("t", [0.001, TC - 0.001, TC, TC + 0.001, 1.2])
def test_physical_prefixes(n, t):
    a = physical(n, 0.0, t)
    for k in range((n - 1) // 2):
        i = np.arange(len(a)) ^ (5 << (n - 3 - 2 * k))
        b = a[np.ix_(i, i)]
        for u in (0.0, 0.042, 9.0, np.inf):
            p = -0.5 * np.expm1(-2 * u)
            mixed = (1 - p) * a + p * b
            for flipped in (False, True):
                exact = root(mixed[np.ix_(i, i)] if flipped else mixed)
                trial = _dense(prefix_root(n, t, k, u, flipped))
                assert np.linalg.norm(exact - trial) < 1.0e-7
        a = np.exp(-t) * a + (-np.expm1(-t)) * b
    assert np.linalg.norm(_dense(prefix_root(n, t, k + 1)) - root(a)) < 1.0e-7


@pytest.mark.parametrize("n", [17, 33, 65])
def test_long_signed_overlap(n):
    for completed in (0, (n - 1) // 2):
        a = prefix_root(n, TC, completed)
        b = root_mpo(n, TC, bath=bool(completed)).tensors
        assert chain_distance(a, b) < 1.0e-12
        assert abs(chain_overlap(a, b) - 1.0) < 1.0e-12
        b[0] *= 1j
        assert abs(chain_overlap(a, b) - 1j) < 1.0e-12
        assert abs(chain_distance(a, b) - np.sqrt(2)) < 1.0e-12
    with pytest.raises(ValueError):
        prefix_root(n, TC, (n - 1) // 2, 0.2)
    with pytest.raises(ValueError):
        prefix_root(n, TC, -1)
    with pytest.raises(ValueError):
        prefix_root(n, TC, 1, np.nan)
