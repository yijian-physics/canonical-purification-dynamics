import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix,matrix_to_mpo
from ..exact_solver_comparison.solvers import exact_ambient_force
from .projected_solver import projected_force
from .full_frame import solve_if_complete
from .test_projected_solver import random_hermitian


@pytest.mark.parametrize("levels",([1.,.57,.23,0.],[1.,-.5,.5,0.]))
@pytest.mark.parametrize("compatible",(True,False))
def test_complete_frame_matches_direct_and_explicit_galerkin(levels,compatible):
    u,_=np.linalg.qr(random_hermitian(2,33)+1j*random_hermitian(2,34))
    x=(u*np.asarray(levels))@u.conj().T
    value=random_hermitian(2,83)
    rhs=x@value+value@x if compatible else value
    xx=matrix_to_mpo(x,2)
    f,info=solve_if_complete(xx,rhs,1e-11,300,1e-12)
    expected,audit=exact_ambient_force(x,rhs)
    g,ref=projected_force(xx,matrix_to_mpo(rhs,2),solver="exact",rtol=1e-11)
    assert info["complete_frame_control"] and info["retained"]==audit["retained"]==ref["retained"]
    assert info["status"]==("converged" if compatible else "incompatible_kernel")
    assert info["linear_method"]==("lsmr" if min(levels)<0 else "pcg")
    np.testing.assert_allclose(matrix(f),matrix(g),atol=5e-10)
    np.testing.assert_allclose(matrix(f),expected,atol=5e-10)


@pytest.mark.parametrize("zero_source",(False,True))
def test_zero_coefficient_and_empty_retained_range(zero_source):
    x=np.zeros((4,4))
    rhs=x if zero_source else np.eye(4)
    f,info=solve_if_complete(matrix_to_mpo(x,2),rhs,1e-9,30,1e-12)
    assert info["iterations"]==info["matvecs"]==info["retained"]==0
    assert info["range_policy"]=="zero_operator" and info["dimension"] is None
    assert info["status"]==("converged" if zero_source else "incompatible_kernel")
    np.testing.assert_allclose(matrix(f),0.,atol=1e-14)
    np.testing.assert_allclose(info["null_source_norm"],np.linalg.norm(rhs))


def test_incomplete_real_tangent_defers_to_normal_solver():
    n=5
    x=np.diag([1.]+[0.]*(2**n-1))
    assert solve_if_complete(matrix_to_mpo(x,n,1),x,1e-8,25,1e-12) is None
