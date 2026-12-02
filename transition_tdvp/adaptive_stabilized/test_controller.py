import numpy as np
import pytest

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from transition_tdvp.benchmarks import get_model
from transition_tdvp.swssb_relaxation import UniformOddStart
from . import controller as c


def states(model,times,**opts):
    return list(c.evolve(model,times,c.Config(**opts)))


def test_transaction_rolls_back_all_tensors_metadata_and_reaches_requested_times():
    model=UniformOddStart(4,.44)
    hist=states(model,[0,.08,.2],support="odd",h0=.2,atol=1e-5,witness_mode="off")
    current=hist[0][1]
    originals=[v.copy() for m in (current.x,current.h) for v in m.tensors]
    rejected=0
    for row,cp in hist[1:]:
        if row["kind"]=="rejected":
            rejected+=1
            assert cp is current
            assert all(np.array_equal(v,w) for v,w in zip(originals,[t for m in (cp.x,cp.h) for t in m.tensors]))
        elif row["kind"]=="accepted":
            assert cp.accepted==current.accepted+1
            assert cp.local_error_sum>=current.local_error_sum
            current=cp
            originals=[v.copy() for m in (cp.x,cp.h) for v in m.tensors]
    assert rejected
    assert [cp.time for r,cp in hist if r["observation"]]==[0.,.08,.2]
    assert hist[-1][1].time==.2


def test_forced_solver_failure_respects_minimum_and_budget(monkeypatch):
    model=UniformOddStart(4,.44)
    def failed(model,stage,*args):
        return np.zeros_like(matrix(stage)),dict(reliable=False)
    monkeypatch.setattr(c,"force",failed)
    hist=states(model,[0.,.1],h0=.1,h_min=.025)
    assert [r["width"] for r,_ in hist if r["kind"]=="rejected"]==[.1,.05,.025]
    assert hist[-1][0]["status"]=="budget_exhausted"
    assert all(cp is hist[0][1] for _,cp in hist)
    assert hist[-1][0]["requested_final"]==.1
    hist=states(model,[.1],h0=.1,max_rejects=1)
    assert [r["kind"] for r,_ in hist]==["initial","rejected","failed"]


def test_initial_and_midpoint_opening_use_incoming_numerical_pair(monkeypatch):
    model=get_model("fermion",3,0.)
    cfg=c.Config(chi_x=4,chi_h=4,support="dark",h0=.01)
    structure=c.Structure(model.n,cfg.support)
    checkpoint=c.initial(model,cfg,structure)
    # Force a delayed detection at stage two; confirmation and the finite
    # channel must receive the original root even when the trial midpoint changed.
    actual=c.opening_probe
    original_step=c.opening_step
    originals=[]
    seen=[]
    def probe(model,x,**kwargs):
        audit=actual(model,x,**kwargs)
        seen.append(matrix(x))
        audit["trigger"]=len(seen)>1
        return audit
    def opening(model,x,h,*args,**kwargs):
        originals.append(x)
        return original_step(model,x,h,*args,**kwargs)
    def synthetic(model,stage,width,cfg,structure,tol):
        k=np.zeros_like(matrix(stage)); k[0,-1]=k[-1,0]=.1
        return k,dict(reliable=True)
    monkeypatch.setattr(c,"opening_probe",probe)
    monkeypatch.setattr(c,"opening_step",opening)
    monkeypatch.setattr(c,"force",synthetic)
    cfg=c.replace(cfg,active=False)
    out,path,_=c._interval(model,checkpoint,.001,cfg,structure,.001)
    assert path["opening"] and path["opening_stage"]==1 and originals==[checkpoint.x]
    assert out.time==.001 and path["event"]["witness_support_fill"]>=0
    assert path["retraction"]["forbidden"]<1e-24


def test_rank_seed_and_root_only_information(monkeypatch):
    model=get_model("fermion",4,0.)
    def forbidden(*args,**kwargs):
        raise AssertionError("independent physical reference accessed")
    monkeypatch.setattr(type(model),"reference_root",forbidden)
    monkeypatch.setattr(type(model),"reference",forbidden)
    hist=states(model,[0.,.001,.0015],chi_x=16,chi_h=16,support="dark",atol=.001,seed_time=.001)
    assert hist[-1][1].time==.0015
    event=hist[1][0]["paths"][0]
    assert hist[1][0]["preparation"] and event["event"]["rank_finite_channel"]==8
    assert event["event"]["seeded_witness_ties"]<event["event"]["old_witness_ties"]
    projector=c.Structure(4,"dark").projector
    assert np.linalg.norm((np.eye(16)-projector)@matrix(hist[-1][1].x))<1e-12


def test_odd_support_survives_coherences_factor_compression_and_bond_limit():
    n=4
    rng=np.random.default_rng(321)
    mask=c.odd_mask(n)
    a=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8))
    factor=np.zeros((16,16),complex)
    factor[np.ix_(mask,mask)]=c.herm(a)
    raw=factor@factor
    structure=c.Structure(n,"odd")
    x,info=structure.retract(raw,4,"polar")
    h=structure.store(factor,3)
    assert x.bond_dimension()<=4 and h.bond_dimension()<=3
    assert structure.forbidden(matrix(x))==0 and structure.forbidden(matrix(h))==0
    assert info["offdiagonal"]>.01
    hist=states(UniformOddStart(n,.44),[0,.1],chi_x=4,chi_h=3,support="odd",atol=.001)
    for r,cp in hist:
        assert structure.forbidden(matrix(cp.x))==structure.forbidden(matrix(cp.h))==0.
        for path in r.get("paths",[]):
            for s in path["stages"]:
                assert s["retraction"]["forbidden"]==0
                assert all(solve["used_forbidden"]==0 for solve in s["force"]["solves"])


def test_passive_solver_noninterference_and_matched_exact_force():
    model=UniformOddStart(4,.44)
    params=dict(chi_x=4,chi_h=2,support="odd",h0=.02,witness_mode="passive",adaptive=False)
    a=states(model,[.02,.04],backend="davidson",**params)
    b=states(model,[.02,.04],backend="davidson",witness_solver="exact",**params)
    e=states(model,[.02,.04],backend="exact",**params)
    for (_,x),(_,y),(_,z) in zip(a,b,e):
        np.testing.assert_array_equal(matrix(x.x),matrix(y.x))
        np.testing.assert_allclose(matrix(x.x),matrix(z.x),atol=1e-12)


def test_adaptive_bond_retry_is_transactional():
    model=UniformOddStart(6,.44)
    hist=states(model,[.15],chi_x=2,chi_h=4,chi_max=8,support="odd",atol=.005,
                h0=.15,bond_tolerance=1e-6,witness_mode="off")
    increases=[(r,cp) for r,cp in hist if "retry_chi_x" in r]
    assert increases and hist[-1][1].time==.15
    for r,cp in increases:
        assert r["kind"]=="rejected" and r["retry_chi_x"]>cp.chi_x
    assert hist[-1][1].chi_x>2


def test_range_audit_opposite_sign_source_and_protected_kernel():
    x=np.diag([1.,-1.,0]); b=np.zeros_like(x)
    b[0,1]=b[1,0]=1
    r=c._range_audit(x,b,1e-12)
    assert r["null_source"]==r["opposite_sign_null_source"]==np.sqrt(2.)
    assert c._range_audit(x,np.diag([.2,0,0]),1e-12)["null_source"]==0
    with pytest.raises(ValueError):
        c.Config(atol=0,rtol=0)


def test_fixed_equal_mesh_has_exactly_forty_intervals():
    hist=states(UniformOddStart(3,.44),np.linspace(0,8,41),h0=.2,adaptive=False,
                support="odd",witness_mode="off",backend="exact",chi_x=2,chi_h=2)
    assert [cp.time for r,cp in hist if r["kind"]=="accepted"]==list(np.linspace(0,8,41)[1:])
    assert hist[-1][1].accepted==40


def test_opt_in_exact_fallback_keeps_projected_equation(monkeypatch):
    model=UniformOddStart(4,.44)
    cfg=c.Config(backend="galerkin",chi_x=2,chi_h=2,projected_exact_fallback=True)
    struct=c.Structure(4,"odd")
    cp=c.initial(model,cfg,struct)
    original=c._one_force
    def inject(stage,a,rhs,backend,structure,cfg,rtol,budget):
        k,r=original(stage,a,rhs,backend,structure,cfg,rtol,budget)
        if backend=="galerkin":
            r.update(status="iteration_limit",projected_residual_abs=1e3)
        return k,r
    monkeypatch.setattr(c,"_one_force",inject)
    k,r=c.force(model,cp.x,.01,cfg,struct,.001)
    z,_=c.force(model,cp.x,.01,c.replace(cfg,backend="exact_projected"),struct,.001)
    np.testing.assert_allclose(k,z,atol=1e-12)
    assert r["dense_projected_fallback"] and r["reliable"]
    assert r["solves"][-1]["backend"]=="exact_projected"
    _,refused=c.force(model,cp.x,.01,c.replace(cfg,projected_exact_fallback=False),struct,.001)
    assert not refused["reliable"] and "dense_projected_fallback" not in refused


def test_constrained_bridge_retries_factor_bond_independently():
    model=get_model("fermion",4,0.)
    hist=states(model,[0,.001],chi_x=16,chi_h=2,chi_h_max=16,support="dark",seed_time=.001)
    rejected=[r for r,_ in hist if r["kind"]=="rejected"]
    assert rejected and rejected[0]["reasons"]==["unresolved_opening_factor_support"]
    assert rejected[0]["paths"][0]["opening_factor_support_defect"]>.01
    assert all(r["chi_x"]==16 and r["retry_chi_h"]>r["chi_h"] for r in rejected)
    assert hist[-1][1].time==.001
    assert c.Structure(model.n,"dark").forbidden(matrix(hist[-1][1].h))<1e-20
