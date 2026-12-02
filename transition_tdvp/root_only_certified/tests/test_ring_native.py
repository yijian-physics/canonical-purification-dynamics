"""Tests of the diagonal TN specialization against independent finite matrices (observer only)."""
from unittest.mock import patch
import numpy as np
from transition_tdvp.root_only_certified.ring_tt import uniform,rounded,add,positivity,weights,source
from transition_tdvp.root_only_certified.ring_solver import Frame,force,jacobi
from transition_tdvp.root_only_certified.ring_native import Case,evolve
from transition_tdvp.root_only_certified.ring_observer import vector
from transition_tdvp.swssb import swssb_generator
from transition_tdvp.spcg_galerkin_scaling.ring_force import forces


def perturbed(n=6):
    x=uniform(n)
    # Positive on all odd configurations, generic parity-resolved interior.
    a=uniform(n)
    for j,b in enumerate(a.a):a.a[j]=b*np.array([.8+j*.01,1.08])[None,:,None]
    return rounded(add(x,a,.24),4,normalize=True)[0]


def test_odd_tangent_and_cached_diagonal():
    x=perturbed()
    f=Frame(x);eye=np.eye(f.dimension)
    B=np.column_stack([vector(f.decode(v)) for v in eye])
    xv=vector(x);active=xv!=0
    np.testing.assert_allclose(B.T@B,eye,atol=2e-13)
    np.testing.assert_allclose(B[~active],0.)
    K=B.T@((2*xv[:,None])*B)
    np.testing.assert_allclose(1/jacobi(f),np.diag(K),atol=3e-13)
    low,high,_=positivity(x)
    assert low<=xv[active].min()+1e-13 and high>=xv[active].max()-1e-13
    for a in ('A','G'):
        value,info=force(x,.44,a,16,rtol=1e-9,budget=100)
        rhs=swssb_generator(6,.44)@(xv*xv)
        oracle=forces(xv,x.a,rhs,'E-A' if a=='A' else 'E-G')[0]
        np.testing.assert_allclose(vector(value),oracle,atol=3e-8)
        assert info['converged'] and info['post_tangent_full']>=0
    for j,w in enumerate(weights(x)):
        b=(xv*xv).reshape(2**j,2,-1).sum(axis=(0,2))**-.5
        np.testing.assert_allclose(w,b/b.max(),atol=2e-14)


def test_wrapped_generator_and_no_full_export():
    x=perturbed(8);rv=vector(x)
    y,err,_=source(x,.42,8)
    assert np.linalg.norm(vector(y)-swssb_generator(8,.42)@(rv*rv))<=err+2e-12
    with patch('transition_tdvp.swssb.swssb_generator',side_effect=AssertionError("explicit population generator")), \
         patch('transition_tdvp.spcg_galerkin_scaling.ring_reference.references',side_effect=AssertionError("reference oracle")), \
         patch('transition_tdvp.root_only_certified.ring_observer.vector',side_effect=AssertionError("dense export")):
        for a in ('A','G'):
            c=Case(12,.44,2,a,.02,.01,32,rtol=1e-5)
            rows=[r for r,_ in evolve(c)];assert rows[-1]['kind']=='completed'
            assert sum(len(r.get('stages',[])) for r in rows)==4


def test_strict_rollback_and_accepted_bound():
    c=Case(6,.44,4,'G',.02,.02,16,adaptive='strict0.0001')
    prev=None
    rejected=False
    for r,x in evolve(c):
        if r.get('accepted') is False:
            assert x is prev
            assert r['candidate_cp']>r['allowance'];rejected=True
        if r.get('accepted'):assert r['cp_upper']<=r['allowance']
        prev=x
    assert rejected



def test_paired_mpo_and_lossless_cold_continuation():
    from factor_tdvp.tangent_solver import matrix
    from transition_tdvp.root_only_certified.ring_native import pack,fetch
    from transition_tdvp.root_only_certified.ring_observer import as_mpo
    from transition_tdvp.spcg_galerkin_scaling.projected_solver import projected_force
    x=perturbed(4);z=vector(x);rhs=source(x,.44,16)[0]
    g,_=force(x,.44,"G",16,rtol=1e-10)
    low,_,_=positivity(x,visits=256)
    y,_=projected_force(as_mpo(x),as_mpo(rhs),support="odd",solver="product",
        positive_lower_bound=low,rtol=1e-10,atol=1e-14,maxiter=100)
    v=matrix(y);v=v-np.diag(z)*np.vdot(np.diag(z),v).real
    np.testing.assert_allclose(v,np.diag(vector(g)),atol=1e-9)
    c=Case(6,.44,4,"G",.1,.05,16)
    run=list(evolve(c));mid=next((r,x) for r,x in run if r.get("accepted"))
    val,charge=pack(mid[1]);reconstructed=fetch({"x0":val,"q0":charge},0,6)
    for a,b in zip(mid[1].a+mid[1].q,reconstructed.a+reconstructed.q):np.testing.assert_array_equal(a,b)
    resumed=list(evolve(c,reconstructed,mid[0]["t"],mid[0]["index"]))
    for a,b in zip(run[-1][1].a,resumed[-1][1].a):np.testing.assert_array_equal(a,b)
