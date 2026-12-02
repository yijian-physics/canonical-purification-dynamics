import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from transition_tdvp.projected import _COORDS, _transform, projected_force
from .solvers import dense_columns, exact_ambient_force, exact_projected_force, make_frame


def test_ambient_complex_positive_against_kronecker_direct():
    rng = np.random.default_rng(428)
    a = rng.standard_normal((4,4)) + 1j*rng.standard_normal((4,4))
    x = a @ a.conj().T + np.eye(4)
    z = rng.standard_normal((4,4)) + 1j*rng.standard_normal((4,4))
    rhs = z + z.conj().T
    f, diag = exact_ambient_force(x,rhs)
    direct=np.kron(x,np.eye(4))+np.kron(np.eye(4),x.T)
    np.testing.assert_allclose(f,np.linalg.solve(direct,rhs.ravel()).reshape(4,4),atol=2e-14)
    assert diag["status"] == "converged" and diag["nullity"] == 0


def test_kernel_and_opposite_sign_null_directions():
    x = np.diag([1.,-1.,0.])
    src = np.array([[2.,1j,2.],[-1j,3.,-1j],[2.,1j,3.]])
    f, diag = exact_ambient_force(x,src)
    np.testing.assert_allclose(f, [[1,0,2],[0,-1.5,1j],[2,-1j,0]],atol=1e-15)
    assert diag["nullity"] == 3 and diag["opposite_sign_null_pairs"] == 2
    assert diag["status"] == "incompatible_kernel"
    np.testing.assert_allclose(diag["null_source_norm"],np.sqrt(11))
    # Compatible singular PSD equation and rank-opening incompatible source.
    x = np.diag([1.,0.])
    f, _ = exact_ambient_force(x,np.array([[2.,3.],[3.,0.]]))
    np.testing.assert_allclose(f,[[1,3],[3,0]])
    _, diag = exact_ambient_force(x,np.diag([-1.,1.]))
    assert diag["null_source_norm"] == 1 and diag["residual_abs"] == 1


def test_explicit_frame_matches_decode_and_production_lsmr():
    n = 4
    loc = np.array([[.7,.1j],[-.1j,.4]])
    x = np.kron(np.kron(loc,loc),np.kron(loc,loc))
    root = matrix_to_mpo(x,n)
    frame = make_frame(root)
    b = dense_columns(frame)
    rng = np.random.default_rng(19)
    coords = rng.standard_normal(frame.dimension)
    np.testing.assert_allclose((b@coords).reshape(x.shape),matrix(_transform(frame.decode(coords),_COORDS.T)),atol=1e-13)
    np.testing.assert_allclose(b.conj().T@b,np.eye(frame.dimension),atol=1e-13)
    src = rng.normal(size=x.shape)+1j*rng.normal(size=x.shape)
    src = src+src.conj().T
    f, info = exact_projected_force(root,src,explicit=True,verify=True)
    fi, _ = projected_force(root,matrix_to_mpo(src,n),rtol=1e-11,maxiter=600)
    np.testing.assert_allclose(f,matrix(fi),atol=3e-8)
    assert info["full_residual_abs"] > 1. and info["projected_residual_abs"] < 1e-11


def test_exact_full_frame_shortcut_against_explicit_projected():
    rng = np.random.default_rng(22)
    a = rng.standard_normal((16,16))+1j*rng.standard_normal((16,16))
    x = np.eye(len(a)) + a@a.conj().T
    root = matrix_to_mpo(x,4)
    src = np.eye(len(a))
    full, info = exact_projected_force(root,src)
    explicit, audit = exact_projected_force(root,src,explicit=True,verify=True)
    assert info["backend"] == "projected_full_frame_ambient_equivalent"
    assert audit["dimension"] == 256
    np.testing.assert_allclose(full,explicit,atol=2e-13)
