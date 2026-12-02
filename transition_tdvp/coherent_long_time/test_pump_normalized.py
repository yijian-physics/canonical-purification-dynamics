import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from ..coherent import make_fermion
from .pump import PumpRoot
from .pump_schmidt import schmidt_mpo
from .pump_normalized import normalized_hermitian, normalized_error_bound


def test_signed_normalized_physical_root():
    n, t = 8, 8.0
    state, info = schmidt_mpo(PumpRoot.vacuum(n).advance(t), 32)
    x, rec = normalized_hermitian(state, info["signed_export_upper"])
    y = matrix(x)
    target = make_fermion(n).reference_root(t)
    assert np.linalg.norm(y - y.conj().T) < 1e-13
    assert abs(np.trace(y @ y) - 1) < 1e-12
    assert np.linalg.norm(y - target) <= rec["signed_normalized_upper"] + 1e-12


def test_tight_radial_bound_and_complex_projection():
    error = 0.6
    root = np.diag([1.0, 0.0])
    direction = np.diag([np.sqrt(1 - error * error), error])
    candidate = np.sqrt(1 - error * error) * direction
    assert np.linalg.norm(candidate - root) == pytest.approx(error)
    x, receipt = normalized_hermitian(matrix_to_mpo(candidate, 1), error)
    assert np.linalg.norm(matrix(x) - root) == pytest.approx(
        receipt["signed_normalized_upper"]
    )
    candidate = candidate.astype(complex) + 1j * 0.2 * np.eye(2)
    x, _ = normalized_hermitian(
        matrix_to_mpo(candidate, 1), np.linalg.norm(candidate - root)
    )
    assert np.allclose(matrix(x), direction)
    for invalid in (-0.01, 1, np.nan):
        with pytest.raises(ValueError):
            normalized_error_bound(invalid)
