"""Small-chain complete-frame Galerkin validation using physical eigenbasis coordinates."""
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator,cg,lsmr
from factor_tdvp.tangent_solver import matrix,matrix_to_mpo
from ..davidson import herm
from ..method_a import _product_weight
from ..exact_solver_comparison.solvers import make_frame


def solve_if_complete(stage,rhs,rtol,budget,cutoff):
    """Return None for a restricted tangent. Use a dense physical eigensystem only for validation.

    If B spans all Hermitian variations, physical eigenbasis coordinates are an
    isometric representation of the same real tangent (stored in complex matrix
    form). The Sylvester action is diagonal there. The product congruence is
    restricted to the same resolved pairs as the Euclidean pseudoinverse.
    """
    if stage.n>8:return None
    started=perf_counter()
    a=matrix(stage)
    rhs=np.asarray(rhs)
    if (a.shape!=rhs.shape or not np.isfinite(rhs).all() or not np.isfinite(a).all()
        or np.linalg.norm(rhs-rhs.conj().T)>1e-10*max(np.linalg.norm(rhs),1e-300)
        or np.linalg.norm(a-a.conj().T)>1e-10*max(np.linalg.norm(a),1e-300)):
        raise ValueError("matching Hermitian source and coefficient required")
    if not (0<rtol<1 and 0<cutoff<1 and budget>=1):raise ValueError("invalid solve tolerance or budget")
    a,rhs=herm(a),herm(rhs)
    zero=not np.any(a)
    frame=None if zero else make_frame(stage)
    if frame is not None and frame.dimension!=rhs.size:return None
    eig,u=np.linalg.eigh(a)
    sums=eig[:,None]+eig
    floor=cutoff*np.max(abs(sums))
    keep=np.abs(sums)>floor
    d=sums[keep]
    b=u.conj().T@rhs@u
    target=b[keep]
    nr=float(np.linalg.norm(rhs))
    null=float(np.linalg.norm(b[~keep]))
    tol=max(1e-12,rtol*nr)
    setup=perf_counter()-started
    calls=iterations=stop=0
    def apply(z):
        nonlocal calls
        calls+=1
        return d*z
    def count(_):
        nonlocal iterations
        iterations+=1
    clock=perf_counter()
    if not len(d) or np.linalg.norm(target)<=1e-12:
        sol=np.zeros_like(target)
        linear="zero_resolved_source"
    else:
        L=LinearOperator((len(d),len(d)),matvec=apply,rmatvec=apply,dtype=b.dtype)
        if np.all(d>0):
            weight=u.conj().T@_product_weight(stage)@u
            def pre(z):
                y=np.zeros_like(b)
                y[keep]=z
                return (weight@y@weight)[keep]
            metric=LinearOperator(L.shape,matvec=pre,dtype=b.dtype)
            sol,stop=cg(L,target,rtol=rtol,atol=1e-12,maxiter=budget,M=metric,callback=count)
            linear="pcg"
        else:
            sol,stop,iterations,*_=lsmr(L,target,atol=1e-5*rtol,btol=.5*rtol,maxiter=budget,conlim=0)
            linear="lsmr"
    solve_seconds=perf_counter()-clock
    y=np.zeros_like(b)
    y[keep]=sol
    f=matrix_to_mpo(herm(u@y@u.conj().T),stage.n)
    stored=matrix(f)
    er=float(np.linalg.norm(a@stored+stored@a-rhs))
    status="incompatible_kernel" if null>tol else ("converged" if er<=tol*1.00001+20*np.finfo(float).eps*nr else "residual_above_tolerance")
    return f,dict(status=status,iterations=int(iterations),stop=int(stop),requested_metric="product",
          linear_method=linear,dimension=None if zero else frame.dimension,full_frame_dimension=None if zero else frame.dimension,
          dense_range=True,complete_frame_control=not zero,range_policy="zero_operator" if zero else "complete_frame_physical_eigenbasis",
          projected_rhs_norm=nr,projected_residual_abs=er,full_residual_abs=er,null_source_norm=null,retained=int(keep.sum()),
          nullity=int((~keep).sum()),cutoff=cutoff,threshold=float(floor),matvecs=calls,
          system_setup_seconds=setup,solve_seconds=solve_seconds)
