import numpy as np
import pytest

from factor_tdvp.tangent_solver import matrix
from ..coherent import make_fermion, make_s120
from ..swssb_relaxation import UniformOddStart
from .diagnostics import Scorer, odd_mask, odd_operator_retract, parity_retract
from .references import IndependentDensity


def test_charge_truncation_has_exact_support_and_bond():
    rng=np.random.default_rng(4031)
    x=np.diag(rng.normal(size=64))
    for chi in (2,4,8):
        y,info=parity_retract(x,chi)
        dense=matrix(y)
        assert y.bond_dimension()<=chi
        assert np.all(dense[~odd_mask(6)]==0)
        assert np.all(dense[:,~odd_mask(6)]==0)
        assert info["offdiagonal_norm"]==0 and info["odd_support_defect"]==0
        np.testing.assert_allclose(np.linalg.norm(dense),1,atol=1e-14)
    expected=x.copy()
    expected[~odd_mask(6)]=0.
    np.testing.assert_allclose(dense,expected/np.linalg.norm(expected),atol=2e-15)
    even=np.diag((~odd_mask(6)).astype(float))
    with pytest.raises(ValueError,match="no resolvable"):
        parity_retract(even,4)


def test_odd_control_preserves_coherences_hermiticity_and_requested_bond():
    rng=np.random.default_rng(438)
    n=4; d=2**n
    raw=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d))
    x=raw+raw.conj().T
    expected=x.copy()
    expected[~odd_mask(n),:]=0.
    expected[:,~odd_mask(n)]=0.
    for chi in (2,4,16):
        y,info=odd_operator_retract(x,chi)
        assert y.bond_dimension()<=chi
        assert info["odd_support_defect"]==0.
        assert info["hermiticity"]<1e-14
        assert info["offdiagonal_norm"]>0.
    np.testing.assert_allclose(matrix(y),expected/np.linalg.norm(expected),atol=2e-15)


def test_canonical_sign_identity_and_witness_bound_noncommuting():
    model=make_s120(3)
    rng=np.random.default_rng(408)
    a=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8))
    x=(a+a.conj().T)/2
    x/=np.linalg.norm(x)
    eig,u=np.linalg.eigh(x)
    oracle=(u*np.sqrt(np.maximum(eig,0)))@u.conj().T
    score=Scorer(model,4).score(.13,x,oracle)
    assert score["sign_contribution"]>0
    assert abs(score["sign_identity_residual"])<1e-13
    assert abs(score["absolute_move_identity_residual"])<1e-13
    assert abs(score["witness_bound_slack"])<1e-13
    assert score["tt_svd_error"]+1e-14>=score["chi_error_floor"]


def test_zero_odd_projection_and_stored_density_error():
    model=UniformOddStart(4,.44)
    even=(~odd_mask(4)).astype(float)
    x=np.diag(even/np.linalg.norm(even))
    result=Scorer(model,4).score(0,x)
    assert result["parity_projected_cp_error"] is None
    assert not result["parity_projection_resolved"]
    np.testing.assert_allclose(result["cp_error"],np.sqrt(2))
    np.testing.assert_allclose(result["density_trace_error"],2.)


@pytest.mark.parametrize('model',[UniformOddStart(4,.44),make_s120(3),make_fermion(3)])
def test_independent_density_and_reference_schmidt_bounds(model):
    physical=IndependentDensity(model)
    scoring=Scorer(model,1)
    rho,root=scoring.reference(.3)
    np.testing.assert_allclose(physical.at(.3),rho,atol=3e-14)
    np.testing.assert_allclose(physical.at(0),model.initial_density,atol=1e-16)
    rep=scoring.representation(.3)
    assert rep['chi_error_floor']<=rep['tt_svd_error']+1e-13
    if hasattr(model,'fermion') and model.fermion:
        assert abs(scoring.score(.3,root)['dark_weight'])<1e-14
