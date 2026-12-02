import numpy as np
from ..coherent import make_s120
from ..swssb_relaxation import UniformOddStart
from ..exact_solver_comparison.references import IndependentDensity
from ..exact_solver_comparison.witness import witness_endpoint, _negative, _round
from .strict_hybrid import HybridConfig, strict_run
from .witness import fit_guard, polynomial_seed


def test_polynomial_restart_at_blind_kernel_and_passive_root():
    x=np.diag([0.,1.])
    h=np.zeros_like(x)
    assert np.linalg.norm(polynomial_seed(x)[:,0]) < 1e-12
    fits=[]
    for backend in ('exact','davidson','exact_projected','projected'):
        stored,fitted,info=fit_guard(x,h,1,1,tol=1e-4,mode='passive',solver=backend)
        assert np.array_equal(stored,x)
        assert info['nonlinear_stagnation'] and info['restart_accepted']
        assert info['fit_history']==[1.]
        assert info['witness_distance']<2e-7
        assert _negative(x)<=info['witness_distance']+1e-12
        fits.append(fitted@fitted)
    assert max(np.linalg.norm(z-fits[0]) for z in fits)<1e-7


def test_denied_repair_requests_retry_and_legacy_matches_guard():
    for weight,expect in ((1e-4,True),(.1,False)):
        x=np.diag([-np.sqrt(weight),np.sqrt(1.-weight)])
        h=np.diag([0.,(1.-weight)**.25])
        a,_,i=witness_endpoint(x,h,1,active=True)
        b,_,j=fit_guard(x,h,1,1,tol=1e-4,mode='active',policy='legacy',restart=False)
        assert i['repair_accepted']==j['repair_accepted']==expect
        assert np.allclose(a,b,atol=1e-13)
        assert j['needs_retry']==(not expect)
    x=np.diag([-.002,np.sqrt(1.-.002**2)])
    h=np.diag([0.,(1.-.002**2)**.25])
    _,_,loose=fit_guard(x,h,1,1,tol=1e-4,solver='exact')
    _,_,tight=fit_guard(x,h,1,1,tol=1e-7,solver='exact')
    assert loose['repair_accepted'] and tight['needs_retry']


def test_positive_product_can_be_indefinite_after_root_bond_cut():
    v=np.random.default_rng(0).normal(size=(8,2))
    positive=v@v.T
    positive/=np.linalg.norm(positive)
    assert _negative(positive)<1e-12
    assert _negative(_round(positive,2))>.1


def test_strict_never_accepts_impossible_bond_and_retries_same_checkpoint():
    model=UniformOddStart(6,.44)
    targets=IndependentDensity(model)
    # Any access to a scoring reference from the hybrid update would fail.
    model.reference=lambda *args: (_ for _ in ()).throw(AssertionError('scoring data reached update'))
    result=strict_run(model,'swssb',targets,[0.,.2],
                      HybridConfig(1e-5,((4,4,8),),newton=True,max_depth=2))
    assert result['status']=='budget_exhausted' and result['attained_time']==0.
    rows=result['records']
    assert [r['time'] for r in rows]==[0.,.2,.1,.05]
    assert all(r['start']==0. for r in rows)
    assert all(r['accepted']==(r['bound']<=1.e-5) for r in rows)


def test_strict_observer_has_no_influence_on_state_and_enrichment_finishes():
    model=make_s120(4)
    config=HybridConfig(1.e-5,((16,16,16),),newton=True,max_depth=1)
    times=[0.,.001,.00114]
    def adversarial_observer(t,x,h,cap):
        x.fill(0); h.fill(0)
    a=strict_run(model,'s120',IndependentDensity(model),times,config)
    b=strict_run(model,'s120',IndependentDensity(model),times,config,adversarial_observer)
    assert a['status']==b['status']=='completed'
    assert a['attained_time']==times[-1]
    assert [r['bound'] for r in a['records']]==[r['bound'] for r in b['records']]
    assert all(r['accepted'] for r in b['records'])


def test_guarded_product_retraction_respects_odd_bra_and_ket_support():
    from factor_tdvp.tangent_solver import matrix
    from ..exact_solver_comparison.diagnostics import odd_mask, odd_operator_retract
    odd=odd_mask(2)
    x=np.diag([0.,-.002,np.sqrt(1.-.002**2),0.])
    h=np.diag([0.,0.,(1.-.002**2)**.25,0.])
    def store(a, cap):
        mpo,_=odd_operator_retract(a,cap,normalize=False)
        assert mpo.bond_dimension()<=cap
        return matrix(mpo)
    def outside(a):
        return float(np.linalg.norm(a[~odd,:])**2 / np.linalg.norm(a)**2)
    y,f,info=fit_guard(x,h,2,2,tol=1e-4,solver='exact',retract=store,forbidden=outside)
    assert info['repair_accepted']
    for z in (y,f):
        assert np.count_nonzero(z[~odd,:])==np.count_nonzero(z[:,~odd])==0
    assert info['sector_proposed']==0
