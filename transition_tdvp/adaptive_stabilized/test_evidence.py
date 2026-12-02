"""Regression for protected support followed by a physical change of generator."""
import numpy as np

from .switched_pump import measure
from ..swssb_relaxation import UniformOddStart
from ..exact_solver_comparison.diagnostics import odd_mask


def test_fermion_generator_switch_opens_the_formerly_dark_orbital():
    result=measure()
    assert not result["old_generator_confirmation"]["confirmed"]
    assert result["new_generator_confirmation"]["confirmed"]
    assert result["audit"]["rank_before"]==4
    assert result["audit"]["rank_finite_channel"]==8
    assert result["audit"]["old_witness_ties"]>result["audit"]["seeded_witness_ties"]
    np.testing.assert_allclose(result["density_difference_from_incoming_channel"],0,atol=2e-12)
    np.testing.assert_allclose(result["final_dark_occupation"],result["expected_dark_occupation"],atol=2e-12)
    # The finite channel evolves the incoming error; no oracle reset is hidden here.
    assert result["final_cp_error"]>1e-5


def test_swssb_generator_preserves_the_full_odd_operator_block():
    rng=np.random.default_rng(20261129)
    n=5
    mask=odd_mask(n)
    a=rng.normal(size=(2**n,5))+1j*rng.normal(size=(2**n,5))
    a[~mask]=0
    rho=a@a.conj().T
    rhs=UniformOddStart(n,.44).rhs(rho/np.trace(rho))
    assert np.linalg.norm(rhs)>0
    np.testing.assert_allclose(rhs[~mask],0,atol=1e-14)
    np.testing.assert_allclose(rhs[:,~mask],0,atol=1e-14)


def test_positive_product_metric_uses_common_gauge_and_refuses_signed_coefficients():
    from factor_tdvp.tangent_solver import matrix_to_mpo
    from .tangent_preconditioner import compare
    x=np.diag([.7,.4,.2,0.])
    b=np.array([[1.,.2,.1,0.],[.2,.5,.1,0.],[.1,.1,.2,.1],[0.,0.,.1,0.]])
    r=compare(matrix_to_mpo(x,2),b)
    assert r["status"]=="tested_positive_range" and r["min_metric_eigenvalue"]>0
    for trial in r["runs"]:
        assert trial["flag"]==0 and trial["null_gauge"]<1e-12
        assert trial["relative_forward_error"] < 2e-6
    signed=compare(matrix_to_mpo(np.diag([.7,.4,-.2,0.]),2),b)
    assert signed["status"]=="excluded_signed"
