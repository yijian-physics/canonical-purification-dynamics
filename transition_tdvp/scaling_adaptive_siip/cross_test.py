"""Cross-check static, signed and connected crossing diagnostics."""

import numpy as np
import pytest
from .cross import cases
from .cross_audit import signed
from .cross_static import derivative, normalized_tt_error
from ..adaptive_spatial_siip.diagnostic import ref, paired, tt_error


def test_velocity():
    y, v, residual = derivative(5, 0.47)
    h = 2e-5
    fd = paired((ref(5, 0.47 + h) - ref(5, 0.47 - h)) / (2 * h), 5)
    assert residual < 1.0e-10
    assert np.linalg.norm(fd - v) < 1.0e-7
    for cap in (4, 9):
        assert abs(normalized_tt_error(y, cap) - tt_error(y, cap)) < 1.0e-10


def test_sign_sanity():
    fake = dict(error=0.001, drift=1.0e-8, skew=1.0e-8, negative=1.0)
    with pytest.raises(AssertionError):
        signed([fake])


def test_grid_budget():
    rows = dict(cases())
    assert len(rows) == 22
    assert rows["primary_9_0.5"]["seconds"] == 1200
    assert [rows[f"stress_{n}_0.5"]["seconds"] for n in (17, 33, 65)] == [180, 120, 90]
    assert all(rows[f"large_{n}_0"]["seconds"] == 120 for n in (17, 33, 65))
    assert rows["rotated_197863"]["seed"] == 197863
