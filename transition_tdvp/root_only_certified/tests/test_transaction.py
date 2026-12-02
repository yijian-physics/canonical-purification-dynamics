from dataclasses import replace
from fractions import Fraction as F
import numpy as np
import pytest
from scipy.linalg import expm
from transition_tdvp.root_only_certified.ablations import Trial
from transition_tdvp.root_only_certified.controller import evolve,signed_receipt,Policy
from transition_tdvp.root_only_certified.local_telescope import interval
from transition_tdvp.root_only_certified.rational_ring import generator,words,amplitudes,sqrt_bounds,taylor
from transition_tdvp.root_only_certified.ring_tt import uniform
from transition_tdvp.swssb import swssb_generator
from factor_tdvp.tangent_solver import matrix


class NoObserver:
    def __init__(self,model):self.model=model
    def __getattr__(self,key):
        if key in ("reference","observables","density","score","populations","target_root"):
            raise AssertionError("observer read "+key)
        return getattr(self.model,key)


@pytest.mark.parametrize("method",["hermite","local_channel"])
def test_rollback_and_retry_receipts(method):
    spec=Trial("swssb",4,4,"S-II-P","minimal",.04,mesh="defect",count=1,strict=1e-4)
    model,_,cfg,arm,p=spec.setup()
    p=replace(p,method=method,target=1e-10,max_attempts=4)
    it=evolve(NoObserver(model),spec.times(),cfg,arm,p)
    r0,cp0,_=next(it);old=matrix(cp0.x).copy();rows=list(it)
    assert rows[0][0]["kind"]=="rejected"
    r,cp,segments=rows[0]
    assert cp is cp0 and not segments and cp.accepted==0 and cp.time==0 and cp.h is None
    np.testing.assert_array_equal(matrix(cp.x),old)
    assert r["committed_density"]==r0["committed_density"]
    assert rows[-1][0]["kind"]=="failed"


def test_half_nodes_even_if_only_end_is_observed():
    s=Trial("swssb",4,4,"S-PCG","minimal",.01,mesh="doubling",count=1,tol=.1)
    m,_,cfg,arm,p=s.setup()
    seq=list(evolve(NoObserver(m),s.times(),cfg,arm,p))
    row,_,seg=seq[-1]
    assert row["kind"]=="accepted" and row["observation"]
    assert [z.time for z in seg]==[.005,.01]
    assert row["stages"]==6


def test_signed_endpoint_cannot_inherit_a_psd_bound():
    s=Trial("swssb",4,4,"S-II-P")
    m,_,cfg,arm,p=s.setup()
    _,cp,_=next(evolve(m,[0,.01],cfg,arm,p))
    import copy
    neg=copy.deepcopy(cp.x)
    neg.tensors[-1]=-neg.tensors[-1]
    report=signed_receipt(replace(cp,x=neg,time=.01),0.)
    assert report.cp_bound==pytest.approx(2.)


def test_local_taylor_uses_noncommuting_numerical_input():
    x=np.array([[.7,.2j],[-.2j,-.3]])
    hamiltonian=np.array([[0.,1.],[1.,0.]])
    L=lambda z:-1j*(hamiltonian@z-z@hamiltonian)
    U=expm(-.12j*hamiltonian)
    target=U@x@x@U.conj().T
    from transition_tdvp.root_only_certified.local_telescope import root,trace_norm
    y=np.diag([.55,-.31])
    for degree in (2,6,20):
        b=interval(x,y,.12,L,degree=degree)
        assert trace_norm(y@y-target)<=b["density"]+1e-14
        assert np.linalg.norm(root(y,np.abs)-root(target,np.sqrt))<=b["absolute_cp"]+1e-14


def test_exact_ring_integer_generator_and_directed_sqrts():
    n=4;a=F(11,25);G,d=generator(n,a)
    ref=swssb_generator(n,float(a)).toarray()
    odd=words(n)
    dense=np.array([[dict(col).get(i,0)/d for col in G] for i in range(len(G))])
    np.testing.assert_allclose(dense,ref[np.ix_(odd,odd)],atol=1e-15)
    x,xd=amplitudes(uniform(n))
    for z in (F(0),F(1,8),F(3,4),F(1,2**500)):
        lo,hi=sqrt_bounds(z);assert lo**2<=z<=hi**2
    q,qd,tail,k=taylor(G,d,x,xd,F(1,5))
    pct=np.array([float(F(v,qd)) for v in q])
    truth=expm(.2*dense)@np.square([float(F(v,xd)) for v in x])
    np.testing.assert_allclose(pct,truth,rtol=0,atol=3e-16)
    assert tail<=F(1,10**26) and k<64


def test_small_positive_seed_eigenvalue_is_charged_when_clipped():
    from transition_tdvp.root_only_certified.controller import initial_unsigned_bound
    x=np.diag([1.,0.]);physical=np.diag([1.,1e-18])
    assert initial_unsigned_bound(x,physical,1e-18)>=1e-9


def test_native_root_telescope_and_legacy_fro_receipt_agree():
    from types import SimpleNamespace
    from transition_tdvp.root_only_certified.ring_telescope import compose
    c=SimpleNamespace(n=4,alpha=.44,name="test",chi=2,arm="G")
    start=dict(t=0.,cp=1e-10)
    end=dict(t=.1,cp=.1,root_lower=.2,density_bound=.001,rank_bound=8,
             bounds={"hermite":{"rank_fro":.0001*np.sqrt(8)}})
    a=compose(c,[start,end],.2)
    b=compose(c,[start,dict(end,fro_integral={"hermite":.0001}),dict(end,t=.3,root_lower=-1)],.2)
    assert len(a)==len(b)==1
    assert a[0]["upper"]==pytest.approx(b[0]["upper"])
    assert a[0]["upper"]<np.sqrt(end["density_bound"])
