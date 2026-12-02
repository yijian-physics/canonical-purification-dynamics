import numpy as np
from factor_tdvp.tangent_solver import tn, matrix, matrix_to_mpo
from ..exact_solver_comparison.diagnostics import parity_retract, odd_operator_retract
from .scan_reference import populations, profiles, representation
from .scan_tdvp import parity_round, parity, project_two, integrate


def test_diagonal_specialization_matches_generic_two_site_projection_and_storage():
    n, chi = 6, 4
    rng = np.random.default_rng(42)
    mask = parity(n).astype(bool)
    seed = mask*(.4+rng.random(2**n))
    force = mask*rng.normal(size=2**n)
    x, cores, _=parity_round(seed,n,chi)
    train, _=parity_retract(np.diag(seed),chi)
    general, _=odd_operator_retract(np.diag(seed),chi)
    assert np.linalg.norm(np.diag(x)-matrix(train))<1e-13
    assert np.linalg.norm(np.diag(x)-matrix(general))<1e-12
    projector=tn.tangent_project_two(train,matrix_to_mpo(np.diag(force),n))
    vel=matrix(projector)-np.diag(x)*(force@x)
    assert np.linalg.norm(np.diag(project_two(x,cores,force))-vel)<1e-11


def test_uniform_odd_geometry_and_floor():
    n=8
    p=parity(n)/(2**(n-1))
    info=profiles(p,n)
    np.testing.assert_allclose(list(info["full_exterior_cmi"].values()),np.log(2),atol=1e-14)
    assert max(abs(k["cmi"]) for k in info["local"].values())<2e-14
    assert representation(np.sqrt(p),n)["bonds"]["2"]["floor"]<1e-14


def test_coarse_specialization_replays_sector_control():
    n=6
    x0=np.sqrt(parity(n)/(2**(n-1)))
    for audit,x in integrate(n,.44,4,x0,[0.,8.],1e-4,h0=.2,adaptive=False):
        if x is not None:
            assert np.all(x[parity(n)==0]==0.)
    ref=np.sqrt(next(populations(n,.44,"uniform",[8.])))
    assert audit["kind"]=="observe" and abs(np.linalg.norm(x-ref)-.0523880)<1e-6


def test_sparse_hermitian_coordinates_match_dense_on_coherences_and_degeneracies():
    from .charge_basis import sparse_real_basis
    from ..exact_solver_comparison.diagnostics import _real_basis
    perm=np.array([4,2,1,3,0])
    np.testing.assert_array_equal(sparse_real_basis(perm).toarray(),_real_basis(perm))
    rng=np.random.default_rng(112)
    n=5
    mask=parity(n).astype(bool)
    z=np.zeros((2**n,2**n),complex)
    odd=rng.normal(size=(sum(mask),sum(mask)))+1j*rng.normal(size=(sum(mask),sum(mask)))
    z[np.ix_(mask,mask)]=odd+odd.conj().T
    pair=np.zeros_like(z)
    i,j=np.flatnonzero(mask)[[0,-1]]
    pair[i,i]=pair[j,j]=.5
    pair[i,j]=.5j
    pair[j,i]=-.5j
    for state,chi in [(z,7),(pair,3),(pair,4),(np.diag(mask.astype(float)),1),
                       (np.diag(mask.astype(float)),2)]:
        a,ma=odd_operator_retract(state,chi)
        b,mb=odd_operator_retract(state,chi,real_basis=sparse_real_basis)
        x,y=matrix(a),matrix(b)
        assert np.linalg.norm(x-y)<2e-12
        np.testing.assert_allclose(np.linalg.eigvalsh(x),np.linalg.eigvalsh(y),atol=2e-12)
        assert abs(ma["change_norm"]-mb["change_norm"])<2e-12
        assert mb["odd_support_defect"]==0 and mb["hermiticity"]<2e-12 and mb["bond"]<=chi
