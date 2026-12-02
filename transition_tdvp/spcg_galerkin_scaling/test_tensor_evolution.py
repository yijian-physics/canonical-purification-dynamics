import numpy as np
import pytest
from factor_tdvp import tangent_solver
from factor_tdvp.tangent_solver import tn,mpo,matrix,matrix_to_mpo
from ..swssb import make_swssb,SWSSBModel
from ..exact_solver_comparison.diagnostics import odd_mask,odd_operator_retract
from ..adaptive_stabilized.scan_reference import populations
from . import projected_solver
from .tensor_charge import charge_round,diagonal_bounds
from .tensor_evolution import uniform_pair,Options,evolve
from .tensor_reference import uniformized,ring_score,population_score


def test_charge_rounding_general_complex_coherences_and_interval():
    n=4
    rng=np.random.default_rng(23)
    z=rng.normal(size=(2**n,)*2)+1j*rng.normal(size=(2**n,)*2)
    a=(z+z.T.conj())/2
    odd=odd_mask(n)
    for cap in [2,4,12]:
        stored=charge_round(matrix_to_mpo(a,n),cap)
        b=matrix(stored)
        np.testing.assert_allclose(b,matrix(odd_operator_retract(a,cap,normalize=False)[0]),atol=1e-12)
        np.testing.assert_allclose(b, b.conj().T,atol=1e-12)
        assert np.linalg.norm(b[~odd])+np.linalg.norm(b[:,~odd])<1e-12
        assert stored.bond_dimension()<=cap
        exact=np.linalg.eigvalsh(b[np.ix_(odd,odd)])
        lower,upper=diagonal_bounds(stored)
        assert lower<=exact.min()+1e-12 and upper>=max(abs(exact))-1e-12
    assert np.linalg.norm(b-np.diag(b.diagonal()))>1.


@pytest.mark.parametrize("arm",["S-PCG","S-II-P"])
def test_complete_adaptive_smooth_path_without_dense_or_reference(monkeypatch,arm):
    def forbidden(*args,**kwargs):
        raise AssertionError("dense, reference or global tangent matrix was requested")
    model=make_swssb(4,.44)
    pair,support=uniform_pair(model.n)
    config=Options(arm,chi=4,chi_h=4,work=8)
    with monkeypatch.context() as m:
        for module,names in ((tangent_solver,["matrix","matrix_to_mpo"]),(tn,["from_dense","to_matrix","to_interleaved"]),
                             (tn.MPS,["dense"]),(projected_solver,["columns","explicit_system","dense_columns","matrix"]),
                             (SWSSBModel,["reference","rhs","generator","stationary","initial"])):
            for name in names:m.setattr(module,name,forbidden)
        records=list(evolve(model,pair,[0.,.01,.02,.03],support,config))
    assert [r["kind"] for r,_ in records]==["initial"]+["accepted"]*3
    for row,st in records[1:]:
        assert len(row["paths"])==3
        for path in row["paths"]:
            assert len(path["stages"])==2 and path["witness"]["iterations"]>0
            assert path["witness"]["w"]<path["witness"]["initial"]
            for stage in path["stages"]:
                assert stage["root_support"]<1e-12 and stage["post_support"]<1e-12
                assert stage["solves"][-1]["linear_method"] in ("pcg","ambient_product_pcg")
        y=matrix(st.x)
        assert np.linalg.norm(y-y.conj().T)<1e-12
        assert abs(np.linalg.norm(y)-1.)<1e-12
        ref=uniformized(model,st.t,cap=6)
        p=next(populations(4,.44,"uniform",[st.t]))
        score=ring_score(model,st.t,st.x,support.lower(st.x),ref)
        err=population_score(st.x,p)
        assert score["cp_lower"]-2e-12<=err<=score["cp_upper"]+2e-12
        assert np.linalg.norm(matrix(ref[0])-np.diag(p)) <= ref[1]["reference_frobenius_bound"]+1e-13


def test_rejected_attempt_does_not_mutate_incoming_root_and_witness():
    model=make_swssb(4,.44)
    pair,support=uniform_pair(4)
    x,h=matrix(pair.x).copy(),matrix(pair.h).copy()
    records=list(evolve(model,pair,[0.,1.],support,Options("S-PCG",max_rejects=1)))
    assert [r["kind"] for r,_ in records]==["initial","rejected","failed"]
    for _,after in records:
        assert after is pair
        np.testing.assert_array_equal(matrix(after.x),x)
        np.testing.assert_array_equal(matrix(after.h),h)



def test_density_equivalent_wrong_sign_keeps_a_large_cp_upper_bound():
    from .tensor_evolution import product
    model=make_swssb(4,.44)
    pair,supp=uniform_pair(4)
    wrong=tn.scale(pair.x,-1.)
    for lower in (supp.lower(wrong),None):
        obs=ring_score(model,0.,wrong,lower,witness=pair.h)
        assert obs["positivity"]=="absolute-root triangle"
        assert obs["cp_lower"]<=2.<=obs["cp_upper"]+2e-12
        assert obs["density_distance"]<1e-14


@pytest.mark.parametrize("name",["fermion","s120"])
def test_coherent_seeded_smooth_exports_and_observer(name,monkeypatch):
    from ..coherent import make_s120,make_fermion,CoherentChain
    from ..evolution import psd_root
    from .tensor_runs import coherent_seed
    from .coherent_reference import gaussian_root_error,spin_density_mpo
    model=make_fermion(3) if name=="fermion" else make_s120(3)
    pair,support,_=coherent_seed(model,.001)
    def forbidden(*args,**kwargs):
        raise AssertionError("export or physical observer requested in smooth evolution")
    with monkeypatch.context() as m:
        for target,method in ((tn.MPS,"dense"),(tn,"from_dense"),(CoherentChain,"reference"),
                              (CoherentChain,"rhs"),(projected_solver,"explicit_system")):
            m.setattr(target,method,forbidden)
        records=list(evolve(model,pair,[.001,.00101,.00102],support,
                            Options("S-II-P",chi=4,chi_h=4,work=8,adaptive=False)))
    row,st=records[-1]
    assert row["kind"]=="accepted" and st.t==.00102
    methods=[s["solves"][-1]["linear_method"] for p in row["paths"] for s in p["stages"]]
    if name=="fermion":
        assert set(methods)=={"occupied_product_pcg"} and support.leak(st.x)<1e-12
        err=gaussian_root_error(st.x,3,st.t,8)["upper"]
    else:
        assert set(methods)=={"pcg"}
        err=np.linalg.norm(matrix(st.x)-psd_root(matrix(spin_density_mpo(3,st.t))))
    assert err<1e-6


def test_finite_polynomial_witness_restart_from_blind_seed_preserves_root():
    from .tensor_evolution import witness
    pair,support=uniform_pair(4)
    zero=tn.scale(pair.h,0.)
    cfg=Options("S-PCG",chi=4,chi_h=4,work=8,local_tol=1e-6)
    x,h,record=witness(pair.x,zero,support,cfg)
    assert x is pair.x and record["restart"] and not record["repair"]
    assert record["w"]<1e-7 and tn.distance(h,zero)>1e-3
