import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from scalable_cp_witness import fit_witness as original_factor_fit
from .witness import (certificate, frozen_witness, hybrid_endpoint, hybrid_force,
                      witness_endpoint, witness_oracle)


def test_gap_free_certificate_on_wrong_sector_and_wrong_sign():
    reference = np.diag([1.,0.])
    for x in (np.diag([-1.,0.]), np.diag([0.,1.])):
        for h in (np.zeros_like(x),np.diag([.23,.44])):
            info = certificate(x,h,reference)
            assert info['full_rank_bound'] is None
            assert np.linalg.norm(x-reference) <= info['gap_free_bound'] + 1.e-12
            assert np.linalg.norm(np.minimum(np.linalg.eigvalsh(x),0.)) <= info['witness_distance']+1.e-12


def test_full_rank_weighted_bound_and_oracle_on_noncommuting_signed_root():
    rho=np.array([[.6,.17j],[-.17j,.4]])
    x=np.array([[-.32,.40],[.40,.79]])
    x=x/np.linalg.norm(x)
    h=np.array([[.1,.4j],[-.4j,.5]])
    eig,u=np.linalg.eigh(rho)
    root=(u*np.sqrt(eig))@u.conj().T
    err=np.linalg.norm(x-root)
    info=certificate(x,h,rho)
    assert err <= min(info['gap_free_bound'],info['full_rank_bound']) + 2.e-12
    assert np.isclose(np.linalg.norm((x@x-rho)@u / np.sqrt(eig)),
                      info['full_rank_bound']-2*info['witness_distance'])
    oracle=witness_oracle(x,1)
    assert np.isclose(oracle['oracle_distance'],oracle['negative_norm'])
    assert np.isclose(oracle['rounded_oracle_distance'],oracle['negative_norm'])


def test_passive_fit_retains_raw_and_active_repair_checks_physical_change():
    for weight,expected in [(1.e-4,True),(.1,False)]:
        x=np.diag([-np.sqrt(weight),np.sqrt(1.-weight)])
        h=np.diag([0.,(1.-weight)**.25])
        passive, _, a=witness_endpoint(x,h,1)
        np.testing.assert_array_equal(x,passive)
        assert not a['repair_accepted']
        output,factor,b=witness_endpoint(x,h,1,active=True)
        assert b['repair_accepted'] == expected
        if expected:
            assert b['repair_density_trace_change'] < .01
            assert b['witness_distance'] < 1.e-12
            np.testing.assert_allclose(output,factor@factor,atol=1.e-12)
        else:
            assert b['repair_density_trace_change'] > .01
            np.testing.assert_array_equal(output,x)


def test_hybrid_matches_original_factor_fit_and_uses_the_density_defect():
    rho0=np.diag([.62,.38])
    target=np.diag([.61,.39])
    old_x=np.diag(np.sqrt(rho0.diagonal()))
    old_h=np.diag(rho0.diagonal()**.25)
    predicted=old_x+.002*np.array([[0.,1.],[1.,0.]])
    predicted/=np.linalg.norm(predicted)
    tau=.95*rho0+.05*np.eye(2)/2
    anchor=np.diag(tau.diagonal()**(-.125))
    _, original_distance=original_factor_fit(matrix_to_mpo(old_h,1),matrix_to_mpo(predicted,1),
                                              matrix_to_mpo(anchor,1),1,1)
    x,h,a=hybrid_endpoint(old_x,old_h,predicted,target,1,anchor_density=rho0)
    np.testing.assert_allclose(a['predictor_fit_history'][-1],original_distance,atol=1.e-13)
    assert a['accepted_corrections']>0 and a['certified']
    assert np.linalg.norm(x-np.diag(np.sqrt(target.diagonal())))<=a['bound']+1.e-12
    assert abs(np.trace(x@x)-1)<1.e-13
    np.testing.assert_allclose(a['witness_distance'],np.linalg.norm(x-h@h),atol=1.e-13)
    _,_,limited=hybrid_endpoint(old_x,old_h,predicted,target,1,anchor_density=rho0,passes=0,
                                tolerance=1.e-12)
    assert limited['status']=='budget_exhausted' and not limited['certified']


def test_hybrid_predictor_is_two_congruence_proposals_and_not_spectral_inversion():
    rho=np.diag([.55,.45])
    x=np.array([[.71,.11j],[-.11j,.65]])
    rhs=np.array([[.1,.34],[.34,-.1]])
    w=np.diag((.95*rho.diagonal()+.025)**(-.25))
    first=.5*w@rhs@w
    expected=first+.5*w@(rhs-x@first-first@x)@w
    f,a=hybrid_force(x,rhs,rho)
    np.testing.assert_allclose(f,expected,atol=1.e-14)
    assert a['iterations']==2 and a['residual_abs']>1.e-5


def test_fixed_candidate_witness_fits_share_their_exact_linear_limits():
    x=np.array([[.65,.13j],[-.13j,.73]])
    h=np.diag([.43,.57])
    result=frozen_witness(x,h,1,rtol=1.e-9,maxiter=100)
    for label in ('ambient','projected'):
        assert result['increments'][label]['increment_difference']<1.e-10
    for variant in ('exact','davidson','projected','exact_projected'):
        assert result[variant]['fitted_distance'] < result['input_distance']


def test_actual_original_mpo_certifier_bounds_the_calibration_cases():
    from .frozen_witness import certificate_controls

    for case in certificate_controls():
        assert case['actual_cp'] <= case['bound']+1.e-12
        assert case['actual_cp'] <= case['original_gap_free_auxiliary_bound']+1.e-10
        if case['original_linear_bound'] is not None:
            np.testing.assert_allclose(case['full_rank_bound'], case['original_linear_bound'], atol=1.e-12)
