"""Observer tests. No physical-oracle data enters the integrator."""

import numpy as np
import pytest

from factor_tdvp.tangent_solver import matrix

from .reference import TC, cmi, corr, dimer_data, physical, rho, root, root_mpo
from .transition_checks import commutator, joint
from .transition_decay import compressed_cmis


@pytest.mark.parametrize("v", [0.0, 0.5])
def test_product_crossing_and_joint(v):
    initial = rho(5, v, 0.0, True)
    assert initial[0, 0] == 1.0 and np.count_nonzero(initial) == 1
    assert commutator() > 1.0
    for t in [0.2, TC, 1.2]:
        a = rho(5, v, t, True)
        assert np.linalg.norm(a - np.diag(np.diag(a))) > 0.01
        assert np.linalg.norm(a - joint(v, t)) < 1.0e-12
    a = rho(5, v, TC, True)
    assert abs(cmi(a) - (0.6975686805293257 if v else np.log(2))) < 1.0e-10
    assert abs(corr(root(a)) - 1.0) < 1.0e-12


@pytest.mark.parametrize("bath", [True, False])
def test_constant_bond_calibration(bath):
    t = 0.2
    for n, compressed in zip((5, 7), compressed_cmis(t, bath, 3)):
        a = rho(n, 0.0, t, bath)
        y = root_mpo(n, t, bath)
        assert y.bond_dimension() <= 4
        assert np.linalg.norm(matrix(y) - root(a)) < 1.0e-9
        assert abs(compressed - cmi(a)) < 1.0e-11
        assert abs(corr(root(a)) - dimer_data(t, bath)[0] ** ((n - 1) // 2)) < 1.0e-9
        if not bath:
            assert np.linalg.norm(a - physical(n, 0.0, t)) < 1.0e-12
    with pytest.raises(ArithmeticError):
        root(np.diag([1.1, -0.1]))


def test_spatial_opening_and_signed_score():
    from .model import terms
    from .spatial import run, single_jump

    y, cut = single_jump(5, 0.0002, *terms(5, 0.0))
    a = matrix(y)
    assert np.linalg.eigvalsh(a).min() >= -cut - 1.0e-12
    assert np.linalg.norm(a - root(rho(5, 0.0, 0.0002))) < 1.0e-4
    rows, summary = run(5, 0.0001, 0.00011, 20.0, "short")
    assert summary["status"] == "complete" and summary["force_calls"] >= 4
    assert rows[-1]["t"] == 0.00011
    assert summary["peak"] < 0.01
