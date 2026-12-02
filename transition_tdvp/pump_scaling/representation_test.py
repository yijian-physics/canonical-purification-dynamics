"""Independent signed observer checks, including deliberately wrong branch."""

import numpy as np
from factor_tdvp.tangent_solver import matrix, tn
from ..offcritical_siip.pump_study import dense_root
from ..offcritical_siip.pump import reference
from ..coherent_long_time.pump_schmidt import schmidt_mpo
from .representation import score


def test_adaptive_observer_contains_independent_dense_signed_error():
    x, _ = schmidt_mpo(reference(4, 0.31, 1.0), 16)
    actual = np.linalg.norm(matrix(x) - dense_root(4, 0.3, 1.0))
    result = score(x, 0.3, 1.0, target=0.1, initial_bond=2, max_bond=16)
    assert result["lower"] - 1e-12 <= actual <= result["upper"] + 1e-12
    assert result["reference_bond"] > 2 and result["resolved"]


def test_observer_does_not_identify_opposite_root_signs():
    x, _ = schmidt_mpo(reference(4, 0.3, 0.0), 16)
    result = score(tn.scale(x, -1.0), 0.3, 0.0, target=1e-3, initial_bond=4)
    assert result["lower"] > 1.8 and result["resolved"]


def test_reference_budget_can_remain_unresolved():
    x, _ = schmidt_mpo(reference(8, 1.0, 0.0), 64)
    result = score(x, 1.0, 0.0, target=1e-6, initial_bond=1, max_bond=1)
    assert result["lower"] <= 1e-6 < result["upper"]
    assert not result["resolved"] and result["reference_bond"] == 1
