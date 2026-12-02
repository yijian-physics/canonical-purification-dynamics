import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix,matrix_to_mpo,mpo
from ..adaptive_stabilized.controller import Structure
from ..exact_solver_comparison.solvers import exact_ambient_force
from .projected_solver import Problem,explicit_system,jacobi_diagonal,projected_force,columns


def random_hermitian(n,seed=1):
    rng=np.random.default_rng(seed)
    z=rng.normal(size=(2**n,2**n))+1j*rng.normal(size=(2**n,2**n))
    return (z+z.conj().T)/2


def test_real_joint_charge_intersection_and_native_action():
    n=5
    odd=np.array([i.bit_count()%2==1 if hasattr(i,"bit_count") else bin(i).count("1")%2==1 for i in range(2**n)])
    root=Structure(n,"odd").store(random_hermitian(n)*odd[:,None]*odd,4,True)
    rhs=matrix_to_mpo(random_hermitian(n,6),n)
    p=Problem(root,rhs,"odd",1e-12)
    B,K=explicit_system(p)
    rng=np.random.default_rng(533)
    v=rng.normal(size=p.space.dimension)
    f=matrix(p.space.decode(v))
    np.testing.assert_allclose(B.conj().T@B,np.eye(len(v)),atol=3e-12)
    np.testing.assert_allclose(f,f.conj().T,atol=3e-12)
    np.testing.assert_allclose(f[~odd,:],0,atol=3e-12)
    np.testing.assert_allclose(f[:,~odd],0,atol=3e-12)
    np.testing.assert_allclose(np.vdot(matrix(rhs),f).real,p.space.encode(rhs)@v,atol=3e-11)
    np.testing.assert_allclose(p.apply(v),K@v,atol=3e-12)
    # The exact orthogonal support projector commutes with the full tangent
    # projector on this invariant root (including nonzero off-diagonals).
    full=Problem(root,rhs,"none",1e-12)
    F=columns(full.space)
    R=matrix(rhs).copy()
    expected=(F@(F.conj().T@(R*odd[:,None]*odd).ravel()).real).reshape(R.shape)
    np.testing.assert_allclose(matrix(p.space.project(rhs)),expected,atol=3e-11)


def test_marginal_metric_and_jacobi_match_original_coordinate_actions():
    n=4
    z=random_hermitian(n)
    root=matrix_to_mpo(z,n,2)
    x=matrix(root)
    root=matrix_to_mpo((x+x.conj().T)/2,n)
    rhs=matrix_to_mpo(random_hermitian(n,2),n)
    p=Problem(root,rhs,"none",1e-12)
    B,K=explicit_system(p)
    np.testing.assert_allclose(jacobi_diagonal(p.space,p.ops),np.diag(K),atol=1e-12)
    v=np.linspace(-1.,1.,p.space.dimension)
    y=matrix(p.space.decode(v))
    W=np.ones((1,1))
    for w in mpo.product_preconditioner(root):W=np.kron(W,w)
    expected=(B.conj().T@(W@y@W).ravel()).real
    np.testing.assert_allclose(p.metric("product")(v),expected,atol=1e-12)
    assert v@p.metric("product")(v)>0


@pytest.mark.parametrize("signed",[False,True])
def test_null_gauge_and_incompatible_rhs(signed):
    vals=[1.,-.5 if signed else .5,.5,0.]
    root=matrix_to_mpo(np.diag(vals),2)
    b=random_hermitian(2)
    rhs=matrix_to_mpo(b,2)
    exact,audit=exact_ambient_force(np.diag(vals),b)
    f,info=projected_force(root,rhs,solver="product",dense_range=True,rtol=1e-10,maxiter=200)
    assert info["status"]=="incompatible_kernel" and info["linear_method"]=="lsmr"
    np.testing.assert_allclose(matrix(f),exact,atol=2e-11)
    assert abs(info["null_source_norm"]-audit["null_source_norm"])<2e-11


def test_projection_feedback_identity_and_positive_weighted_optima():
    n=4
    site=np.array([[.8,.12],[.12,.45]])
    dense=np.ones((1,1))
    for _ in range(n):dense=np.kron(dense,site)
    root=matrix_to_mpo(dense,n,1)
    f=random_hermitian(n,16)
    rhs=dense@f+f@dense
    p=Problem(root,matrix_to_mpo(rhs,n),"none",1e-12)
    B,K=explicit_system(p)
    a=(B.conj().T@f.ravel()).real
    g=np.linalg.solve(K,p.b)
    off=f-(B@a).reshape(dense.shape)
    coupling=(B.conj().T@(dense@off+off@dense).ravel()).real
    assert np.linalg.norm(g-a)>.01
    np.testing.assert_allclose(g-a,np.linalg.solve(K,coupling),atol=2e-12)
    def loss(v):
        E=(B@v).reshape(dense.shape)-f
        return np.linalg.norm(E),2*np.trace(dense@E@E).real
    assert loss(a)[0]<loss(g)[0] and loss(a)[1]>loss(g)[1]
    # Uniform odd root has a scalar Sylvester action on the admitted subspace.
    odd=np.array([bin(i).count('1')%2==1 for i in range(2**n)])
    xx=matrix_to_mpo(np.diag(odd.astype(float)),n)
    q=Problem(xx,matrix_to_mpo(f*odd[:,None]*odd,n),"odd",1e-12)
    _,K=explicit_system(q)
    np.testing.assert_allclose(K,2*np.eye(len(K)),atol=2e-12)


def test_native_pcg_with_positive_occupied_support_bound(monkeypatch):
    n=4;odd=np.array([bin(i).count('1')%2==1 for i in range(2**n)])
    x=np.diag(odd*np.linspace(.1,1,2**n));rhs=random_hermitian(n,2)*odd[:,None]*odd
    root=matrix_to_mpo(x,n)
    r=matrix_to_mpo(rhs,n)
    full,_=projected_force(root,r,support="odd",solver="exact")
    from . import projected_solver as mod
    monkeypatch.setattr(mod,"matrix",lambda *_:pytest.fail("dense export"))
    for metric in ("identity","product","jacobi"):
        f,info=projected_force(root,r,support="odd",solver=metric,positive_lower_bound=.09,rtol=1e-10,maxiter=200)
        assert info["linear_method"]=="pcg" and info["status"]=="converged" and not info["dense_range"]
        np.testing.assert_allclose(matrix(f),matrix(full),atol=2e-8)



def test_explicit_psd_compatible_range_pcg_has_euclidean_minimum_gauge():
    x=np.diag([1.,.45,0.,0.])
    xx=matrix_to_mpo(x,2)
    trial=random_hermitian(2,731)
    rhs=x@trial+trial@x
    reference,_=exact_ambient_force(x,rhs)
    for metric in ("identity","jacobi","product"):
        force,info=projected_force(xx,matrix_to_mpo(rhs,2),solver=metric,
                                   dense_range=True,rtol=1e-11,maxiter=100)
        assert info["range_policy"]=="explicit_positive_range"
        assert info["status"]=="converged" and info["nullity"]==4
        np.testing.assert_allclose(matrix(force),reference,atol=1e-11)


def test_indefinite_lsmr_fallback_keeps_audited_near_null_level_out():
    x=np.diag([1.,-1.+3e-10,.7,.2])
    rhs=np.zeros_like(x)
    rhs[0,1]=rhs[1,0]=1.
    f,info=projected_force(matrix_to_mpo(x,2),matrix_to_mpo(rhs,2),solver="product",
                           dense_range=True,cutoff=1e-7,rtol=1e-12,atol=1e-13)
    assert info["status"]=="incompatible_kernel" and info["range_policy"]=="explicit_resolved_ls_range"
    np.testing.assert_allclose(matrix(f),0.,atol=1e-11)
    np.testing.assert_allclose(info["projected_residual_abs"],np.sqrt(2.),atol=1e-11)
