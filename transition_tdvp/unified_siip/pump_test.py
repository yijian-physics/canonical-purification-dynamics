import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from .pump import Adapter
from ..offcritical_siip.pump_study import dense_root


@pytest.mark.parametrize("gamma", [0.0, 1.0])
def test_positive_physical_opening_and_signed_probes(gamma):
    a = Adapter(n=4, gamma=gamma)
    x, r = a.open(0.001, 16, 24)
    np.testing.assert_allclose(matrix(x), dense_root(4, 0.001, gamma), atol=2e-12)
    assert a.positivity(x)["negative"] < 1e-13
    assert a.positivity(tn.scale(x, -1))["negative"] > 0.1


def test_common_projected_force_matches_full_sylvester():
    from .solver import SolverConfig

    a = Adapter(n=3, gamma=1.0, predictor=False, metric="identity")
    x = matrix_to_mpo(dense_root(3, 0.2, 1.0), 3, 4)
    f, r = a.force(
        x, 0.2, 4, 8, SolverConfig(iterations=80, rtol=1e-10, restart=80), None
    )
    from ..offcritical_siip.pump_test import dense_rhs

    X, F = matrix(x), matrix(f)
    source = dense_rhs(3, 1.0, X @ X)
    assert np.linalg.norm(X @ F + F @ X - source) / np.linalg.norm(source) < 1e-8


def test_local_partial_trace_check_retains_wrong_sign():
    a = Adapter(n=5, gamma=1.0)
    rho = np.diag([1.0, 0.0])
    from functools import reduce

    good = reduce(np.kron, [rho] * 5)
    x = matrix_to_mpo(good, 5, 1)
    assert a.positivity(x)["negative"] == 0
    assert a.positivity(tn.scale(x, -1))["negative"] > 0
