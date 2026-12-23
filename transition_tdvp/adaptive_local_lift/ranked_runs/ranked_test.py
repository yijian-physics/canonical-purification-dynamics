"""Signed scoring and independent checks of the observer extensions."""

import numpy as np
import pytest
from . import audit, paired_weight, grouped, higher, dense13
from .early import basis, reference
from ...adaptive_spatial_siip.crossing_reference import matrix, physical_prefix


def test_signed_brackets_and_strict_threshold():
    assert audit.classify([dict(error=0.007, delta=0.001)]) == "pass"
    assert audit.classify([dict(error=0.009, delta=0.0011)]) == "inconclusive"
    assert audit.classify([dict(error=0.02, delta=0.003)]) == "failed"


@pytest.mark.parametrize("seed", [99, 731])
def test_dual_trace_bounds(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(10,) * 4) + 1j * rng.normal(size=(10,) * 4)
    x = x / np.linalg.norm(x)
    cores = basis.to_tt(x, 1.0e-13)
    # Separate exact dense trace norm by exchange sectors. The squared
    # block norms add to the full Hilbert-Schmidt norm.
    trace_norm = 0.0
    for ix, k, perm in basis._blocks(4):
        a = x[ix].reshape((3,) * (2 * k)).transpose(perm).reshape(3**k, 3**k)
        trace_norm += np.linalg.svd(a, compute_uv=False).sum()
    paired = paired_weight.bound(cores, 3.0e-4, sweeps=3)
    explicit = grouped.paired(cores, 3.0e-4, sweeps=3)
    assert trace_norm <= paired + 1.0e-11
    assert abs(explicit - paired) < 1.0e-10
    for z in (cores[:1], cores[1:2]):
        if max(z[0].shape) > 20:
            continue
        np.testing.assert_allclose(
            list(higher.square(z))[0], reference.coupled.square(z)[0], atol=1.0e-13
        )


def test_local_product_residual():
    rng = np.random.default_rng(90)
    a = [rng.normal(size=(1, 10, 1)) + 1j * rng.normal(size=(1, 10, 1)) for _ in range(8)]
    trace = 1.0
    for x in a:
        m = np.zeros(16, dtype=complex)
        m[basis.KEEP] = x.ravel()
        trace *= np.linalg.svd(m.reshape(4, 4), compute_uv=False).sum()
    assert paired_weight.bound(a, 1.0e-6, sweeps=2) == pytest.approx(trace, rel=1.0e-5)


def test_dense_export_on_partial_input():
    n = 7
    u = 0.02
    p = -0.5 * np.expm1(-2 * u)
    from unittest.mock import patch

    with patch.object(basis, "to_tt", dense13.bounded):
        target, d = reference.dense_target(n // 2, 0.2, 1, p)
    ref = physical_prefix(n, 0.5, 0.2, 1, u)
    assert np.linalg.norm(matrix(target) - ref) < d + 2.0e-6
    assert np.linalg.norm(-matrix(target) - ref) > 1.99
