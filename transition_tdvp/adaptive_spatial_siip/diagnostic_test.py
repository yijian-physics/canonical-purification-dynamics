"""Static compression and frozen trajectory regression checks."""

import numpy as np

from .diagnostic import paired, tt_error
from .diagnostic_audit import audit


def test_unequal_complex_schmidt_values():
    rng = np.random.default_rng(137)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    a /= np.linalg.norm(a)
    paired_root = paired(a, 2)
    assert np.allclose(paired_root, a.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4))
    s = np.linalg.svd(paired_root, compute_uv=False)
    for k in (1, 2, 3):
        expected = np.sqrt(2 - 2 * np.linalg.norm(s[:k]))
        assert abs(expected - tt_error(paired_root, k)) < 1.0e-12
    assert tt_error(paired_root, 4) < 1.0e-12


def test_frozen_diagnostics():
    audit()
