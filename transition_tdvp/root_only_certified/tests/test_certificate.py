"""Independent algebra, error budget, support, and no-export regression checks."""
import numpy as np
import pytest
from scipy.linalg import expm
from factor_tdvp.tangent_solver import tn,matrix_to_mpo
from transition_tdvp.coherent import make_s120,make_fermion
from transition_tdvp.swssb import make_swssb
from transition_tdvp.evolution import psd_root
from transition_tdvp.root_only_certified.defect_reconstruction import bernstein_defects,evaluate,DenseOps
from transition_tdvp.root_only_certified.certificate import dense_interval,native_interval,trace_norm,CertificateState
from transition_tdvp.root_only_certified.trace_bounds import as_cores,markov_weight,markov_bound,rounded,NativeOps,Approx,fro


def hermitian(d,rng):
    z=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d))
    return (z+z.conj().T)/2


def physical_map(J):
    k=J.conj().T@J
    return lambda q:J@q@J.conj().T-(k@q+q@k)/2


@pytest.mark.parametrize("method",["density","root","hermite"])
def test_bernstein_against_independent_polynomial_derivative(method):
    rng=np.random.default_rng(731)
    a,b=(hermitian(4,rng) for _ in range(2))
    L=physical_map(hermitian(4,rng));h=.07
    c=bernstein_defects(a,b,h,DenseOps(L),(method,))[method]
    q0,q1=a@a,b@b;d=q1-q0;v0,v1=h*L(q0),h*L(q1)
    for u in (0.,.19,.68,1.):
        if method=="density":p,dp=q0+u*d,d
        elif method=="root":
            x=a+u*(b-a);p,dp=x@x,x@(b-a)+(b-a)@x
        else:
            p=q0+u*v0+u*u*(3*d-2*v0-v1)+u**3*(-2*d+v0+v1)
            dp=v0+2*u*(3*d-2*v0-v1)+3*u*u*(-2*d+v0+v1)
        np.testing.assert_allclose(evaluate(c,u),dp-h*L(p),atol=8e-14)
    r=dense_interval(a,b,h,L,methods=(method,),audit=True)
    s=dense_interval(a,b,h,L,methods=(method,),subdivide=2)
    assert r["quadrature"][method]<=s["density_bound"]+1e-12
    assert s["density_bound"]<=r["density_bound"]+1e-12


def test_commuting_stationary_and_physical_branch():
    root=np.diag([1.,0.]);L=physical_map(np.diag([1.,-1.]))
    q=dense_interval(root,root,.02,L,audit=True)
    assert q["density_bound"]==0.
    s=CertificateState().propose(.02,q,witness=99.,root_lower=0.)
    assert s.cp_bound==s.sign_bound==0.
    s=CertificateState().propose(.02,q,witness=1.)
    assert s.cp_bound==np.linalg.norm(-root-root)==2.
    wrong=np.diag([0.,1.])
    C0=trace_norm(wrong@wrong-root@root)
    wrong_branch=CertificateState(density=C0).propose(.02,q,witness=0.)
    assert wrong_branch.cp_bound==pytest.approx(np.linalg.norm(wrong-root))
    assert CertificateState().propose(.02,q).cp_bound is None


def test_cptp_switch_jump_and_rollback():
    initial=np.diag([.6,.4]);x=np.diag(np.sqrt([.62,.38]));actual=initial
    C=CertificateState(density=trace_norm(x@x-actual))
    rng=np.random.default_rng(31);hs=[.015,.02,.03]
    for k,h in enumerate(hs):
        J=[np.array([[0.,1.],[0,0]]),np.array([[1.,1.j],[0,-.4]])][k>0]
        L=physical_map(J)
        S=np.column_stack([L(e.reshape(2,2)).ravel() for e in np.eye(4)])
        actual=(expm(h*S)@actual.ravel()).reshape(2,2)
        trial=psd_root(x@x+h*L(x@x))
        trial=trial+1e-4*hermitian(2,rng)
        trial/=np.linalg.norm(trial)
        # Forbidden/rejected trial has no opportunity to modify ledger.
        rejected=C.propose(C.time+h,7.,witness=1.)
        t=C.time
        inc=dense_interval(x,trial,h,L)
        C=C.propose(t+h,inc,root_lower=np.linalg.eigvalsh(trial)[0])
        assert C.time==rejected.time and C.density<rejected.density
        assert trace_norm(trial@trial-actual)<=C.density+2e-13
        assert np.linalg.norm(trial-psd_root(actual))<=C.cp_bound+2e-13
        if k==0:
            changed=np.diag(np.diag(trial));changed/=np.linalg.norm(changed)
            j=trace_norm(changed@changed-trial@trial)
            C=C.jump(j)
            assert C.cp_bound is None
            trial=changed
        x=trial


def test_rank_opening_from_vacuum():
    J=np.array([[0.,0.],[1.,0.]])
    h=.04
    x0=np.diag([1.,0.]);x1=np.diag(np.sqrt([np.exp(-h),-np.expm1(-h)]))
    out=dense_interval(x0,x1,h,physical_map(J),audit=True)
    assert 0<out["bounds"]["hermite"]["trace"]<out["bounds"]["root"]["trace"]
    assert CertificateState().propose(h,out,root_lower=0.).cp_bound>0


@pytest.mark.parametrize("make",[make_fermion,make_s120])
def test_full_mpo_compression_remainder_and_noncommuting_weight(make,monkeypatch):
    m=make(4);rng=np.random.default_rng(621)
    a,b=[hermitian(16,rng) for _ in range(2)];b=b+2*a;a/=np.linalg.norm(a);b/=np.linalg.norm(b)
    A,B=matrix_to_mpo(a,4),matrix_to_mpo(b,4);h=.03
    dense=dense_interval(a,b,h,m.rhs,subdivide=1,audit=True)
    def forbid(*args,**kwargs):raise AssertionError("no dense export or independent reference")
    monkeypatch.setattr(tn.MPS,"dense",forbid);monkeypatch.setattr(tn,"to_matrix",forbid)
    monkeypatch.setattr(m,"reference",forbid)
    for cap in (1,16):
        got=native_interval(A,B,h,m,methods=("density","root","hermite"),work=cap,subdivide=1)
        if cap==1:assert got["max_coefficient_trace_remainder"]>1.
        for method,bounds in got["bounds"].items():
            for val in bounds.values():assert val>=dense["bounds"][method]["trace"]-4e-12
            if cap==16:
                assert bounds["product"]==pytest.approx(dense["bounds"][method]["product"],rel=2e-12)


def test_diagonal_odd_support_and_conditioned_weights():
    m=make_swssb(5,.44);rng=np.random.default_rng(63)
    odd=np.array([bin(i).count("1")%2==1 for i in range(32)])
    a,b=[np.where(odd,rng.random(32),0.) for _ in range(2)]
    a/=np.linalg.norm(a);b/=np.linalg.norm(b)
    A,B=[tuple(c[:,::3,:] for c in matrix_to_mpo(np.diag(x),5).tensors) for x in (a,b)]
    out=native_interval(A,B,.04,m,diagonal=True,odd_support=True,rank=16,subdivide=1,methods=("density","root","hermite"))
    d=dense_interval(np.diag(a),np.diag(b),.04,m.rhs,subdivide=1,rank=16)
    for method,v in out["bounds"].items():
        assert min(v.values())>=d["bounds"][method]["trace"]-1e-12
    w=markov_weight(A)
    word=lambda i:[(i>>(4-j))&1 for j in range(5)]
    def prob(s):return w[0][s[0]]*np.prod([M[a,b] for M,a,b in zip(w[1],s,s[1:])])
    q=np.array([prob(word(i)) for i in range(32)])
    assert markov_bound(B,w,True)==pytest.approx(np.sqrt(q[odd].sum()*np.sum(b*b/q)),rel=1e-12)
    # Restricting a weight to an unsupported subspace can hide all of a defect.
    D=np.diag([1.,0.]);Qinv=np.diag([0.,1.])
    assert np.linalg.norm(D@Qinv)==0 and trace_norm(D)==1
    with pytest.raises(ValueError):as_cores([np.ones((1,4,1))],True)


def test_population_free_large_observer(monkeypatch):
    m=make_swssb(12,.44)
    from transition_tdvp.spcg_galerkin_scaling.tensor_charge import projector
    P=projector(12)
    cs=[a[:,::3,:].copy() for a in P.tensors];cs[0]/=2**(11/2)
    def forbid(*args,**kwargs):raise AssertionError("forbidden export")
    monkeypatch.setattr(tn.MPS,"dense",forbid);monkeypatch.setattr(tn,"to_matrix",forbid)
    monkeypatch.setattr(m,"reference",forbid);monkeypatch.setattr(type(m),"generator",property(forbid))
    got=native_interval(cs,cs,.01,m,rank=2**11,diagonal=True,odd_support=True)
    assert 0<got["density_bound"]<.1


def test_native_algebra_safe_custom_generator_and_weight_bound():
    m=make_s120(2);a=matrix_to_mpo(np.eye(4)/2,2)
    with pytest.raises(ValueError):
        native_interval(a,a,.1,m,generator=lambda x:x,generator_fro_bound=-1)
    # Direct Lipschitz evidence for a normalized but ill-conditioned auxiliary.
    tau=np.diag([1.-1e-12,1e-12]);iweight=np.diag(1/np.sqrt(np.diag(tau)))
    D=np.array([[-1.,3j],[-3j,.2]])
    assert trace_norm(D)<=np.linalg.norm(D@iweight)
    # Incompatible scalar lower bounds must never result in a finite sign claim.
    with pytest.raises(ValueError):CertificateState().propose(1.,1.,witness=np.nan)


@pytest.mark.parametrize("diagonal",[False,True])
def test_witness_cost_for_actual_complex_factor_and_charged_tail(diagonal):
    from transition_tdvp.root_only_certified.certificate import native_witness
    rng=np.random.default_rng(512);n=3;d=2**n
    x=hermitian(d,rng);h=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d))
    if diagonal:x=np.diag(np.diag(x));h=np.diag(np.diag(h))
    a,b=[matrix_to_mpo(v,n).tensors for v in (x,h)]
    if diagonal:a,b=[[c[:,::3,:] for c in v] for v in (a,b)]
    truth=np.linalg.norm(x-h@h.conj().T)
    assert native_witness(a,b,work=1,diagonal=diagonal)>=truth-5e-12
    assert native_witness(a,b,work=32,diagonal=diagonal)==pytest.approx(truth,abs=5e-12)


def test_odd_projection_charges_wrong_sector_and_coherences():
    from transition_tdvp.root_only_certified.certificate import diagonal_odd_view
    x=hermitian(8,np.random.default_rng(421))
    y,eps=diagonal_odd_view(matrix_to_mpo(x,3))
    odd=np.array([bin(i).count("1")%2==1 for i in range(8)])
    z=np.diag(np.diag(x)*odd)
    assert eps>=trace_norm(z@z-x@x)-1e-12
    v=y[0][0]
    for c in y[1:]:v=(v@c.reshape(c.shape[0],-1)).reshape(-1,c.shape[-1])
    np.testing.assert_allclose(v.ravel(),np.diag(z),atol=2e-13)
    even=np.diag([1.]+[0.]*7)
    _,eps=diagonal_odd_view(matrix_to_mpo(even,3))
    assert eps>=1.-2e-14


def test_initial_binary_allowance_uses_actual_cores_and_no_export():
    from transition_tdvp.root_only_certified.ring_tt import uniform,scale
    from transition_tdvp.root_only_certified.initial_bounds import uniform_odd_initial_bound
    x=uniform(6)
    pure=uniform_odd_initial_bound(x)
    assert 0<pure["density"]<1e-13 and 0<pure["cp"]<1e-13
    pert=scale(x,-.9);v=uniform_odd_initial_bound(pert)
    assert v["density"]>=.19-2e-13 and v["cp"]>=1.9-2e-13
    for j in (0,2,5):
        m=pert.a[j]
        l,r=pert.q[j:j+2]
        forbidden=(l[:,None,None]^np.arange(2)[None,:,None])!=r[None,None,:]
        m[forbidden]=.1
        with pytest.raises(ValueError):uniform_odd_initial_bound(pert)
        m[forbidden]=0.
    # A signed Hermitian density error can remain zero after flipping the root.
    small=uniform(3)
    coeffs=np.array([[[1.,0.],[0.,1.]]])
    small.a=[coeffs,np.array([[[1.,0.],[0.,1.]],[[0.,1.],[1.,0.]]]),np.array([[[0.],[.5]],[[.5],[0.]]])]
    q=uniform_odd_initial_bound(small)
    assert q["cp"]==q["density"]==0
    assert uniform_odd_initial_bound(scale(small,-1.))["cp"]==2.


def test_trivial_cap_uses_actual_stored_root_norm_when_provided():
    x=np.diag([0.,3.]);rho0=np.diag([1.,0.])
    h=dense_interval(x,x,.1,lambda q:0*q)
    state=CertificateState(density=trace_norm(x@x-rho0))
    b=state.propose(.1,h,root_lower=0.)
    assert b.cp_bound==pytest.approx(np.sqrt(10.))
    assert b.cp_bound>=np.linalg.norm(x-rho0)-1e-14
    with pytest.raises(ValueError):state.propose(.1,h,root_lower=0.,root_norm_upper=-.1)
