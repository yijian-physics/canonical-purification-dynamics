"""Independent finite oracles for bounded native coherent dynamics and branch selection."""
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch
import numpy as np

from factor_tdvp.tangent_solver import tn,mpo,matrix,matrix_to_mpo
from transition_tdvp.coherent import make_s120,make_fermion,CoherentChain
from transition_tdvp.root_only_certified.coherent_native import Config,evolve
from transition_tdvp.root_only_certified.coherent_algebra import multiply,white_test,identity,Support,dark_projector
from transition_tdvp.root_only_certified.coherent_opening import prepare
from transition_tdvp.root_only_certified.coherent_switch import open_dark


def test_products_and_dark_support():
    rng=np.random.default_rng(45)
    for n in (2,3,4,5):
        d=2**n
        a=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d))
        b=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d))
        y=multiply(matrix_to_mpo(a,n),matrix_to_mpo(b,n))
        np.testing.assert_allclose(matrix(y),a@b,rtol=1e-11,atol=1e-11)
        p=matrix(dark_projector(n))
        np.testing.assert_allclose(p,p.conj().T,atol=1e-12)
        np.testing.assert_allclose(p@p,p,atol=1e-12)
        assert abs(p.trace().real-d/2)<1e-12


def test_preparation_bound_and_whitening():
    for m in (make_s120(4),make_fermion(4)):
        x,c,s,opening=prepare(m,.001,16,16)
        mat=matrix(x)
        c,sign=white_test(x,c,s)
        assert sign["ok"]
        p=matrix(s.P)
        vals,U=np.linalg.eigh(p)
        on=U[:,vals>.5]
        assert np.linalg.eigvalsh(on.conj().T@mat@on)[0]>=sign["lower"]-1e-10
        assert np.linalg.norm(np.minimum(np.linalg.eigvalsh(mat),0.))<=sign["negative_upper"]+1e-12
        error=np.linalg.svd(mat@mat-m.reference(.001),compute_uv=False).sum()
        assert error<=opening["seed_density_bound"]+1e-12
        _,bad=white_test(tn.scale(x,-1.),c,s,max_updates=2)
        assert not bad["ok"]


def test_no_oracle_or_dense_exports_in_numerical_steps():
    for m in ("s120","fermion"):
        for arm in ("S-II-P","S-PCG"):
            with ExitStack() as patches:
                for attr in ("rhs","reference","_modes","initial_density"):
                    patches.enter_context(patch.object(CoherentChain,attr,side_effect=AssertionError(attr)))
                patches.enter_context(patch.object(type(make_fermion(3)),"reference_root",side_effect=AssertionError("reference root")))
                patches.enter_context(patch.object(tn.MPS,"dense",side_effect=AssertionError("dense export")))
                patches.enter_context(patch.object(tn,"from_dense",side_effect=AssertionError("dense import")))
                cfg=Config(model=m,n=3,chi=4,arm=arm,stop=.0011)
                steps=list(evolve(cfg))
            assert steps[-1][0]["t"]==cfg.stop
            assert steps[-1][0]["kind"]=="accepted"


def test_rank_opening_and_stored_wrong_branch():
    x,c,s,_=prepare(make_fermion(4),.01,16,16)
    y,bad,opening=open_dark(x,.013,16,c)
    assert opening["branch"]["ok"]
    a,b=matrix(y),matrix(bad)
    np.testing.assert_allclose(a@a,b@b,atol=3e-14)
    assert np.linalg.eigvalsh(b).min()<-.01
    assert np.linalg.eigvalsh(a).min()>0
    assert np.linalg.norm(a-b)>.2


def test_strict_seed_rejects_and_ledger_rolls_back():
    cfg=Config(stop=.004,attempts=4)
    events=list(evolve(cfg,1e-4))
    assert events[-1][0]["reason"]=="opening_global_budget" and events[-1][0]["t"]==0.
    log=list(evolve(replace(cfg,model="fermion"),1e-3))
    last=0.
    seen=False
    for q,x in log:
        if q["kind"]=="rejected":
            assert x is None and q["t"]==last
            seen=True
        if x is not None:last=q["t"]
    assert seen and log[-1][0]["reason"]=="attempt_budget"


def test_full_frame_invariant_force_matches_ambient_sylvester_oracle():
    from transition_tdvp.root_only_certified.coherent_force import stage_force
    m=make_fermion(3)
    x,c,s,_=prepare(m,.02,4,16)
    c,sign=white_test(x,c,s)
    a=matrix(x);p=matrix(s.P)
    z,u=np.linalg.eigh(a)
    rhs=u.conj().T@m.rhs(a@a)@u
    denom=z[:,None]+z[None,:]
    f=u@np.divide(rhs,denom,out=np.zeros_like(rhs),where=denom>1e-9)@u.conj().T
    f=p@f@p
    k=f-np.vdot(a,f).real*a
    for mode in ("project_each","invariant"):
        cfg=Config(model="fermion",n=3,chi=4,range_mode=mode,force_tol=1e-9)
        v,_,log=stage_force(x,m,s,c,sign["lower"],1e-4,cfg)
        assert log["ok"]
        np.testing.assert_allclose(matrix(v),k,atol=2e-8)
