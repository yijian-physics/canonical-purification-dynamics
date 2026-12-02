"""Matrix-free occupied-range product PCG when the Hermitian tangent is complete."""
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn,mpo
from .projected_solver import Problem,_solver


def occupied_force(x,rhs,support,rtol,budget):
    """Require BB*=I, so B* (Y -> PYP) B is an exact orthogonal projector."""
    setup=perf_counter()
    p=Problem(x,rhs,"none",1e-12)
    if p.space.dimension!=4**x.n:
        return None,None
    b=p.space.encode(support.restrict(rhs))
    def mask(v):
        return p.space.encode(support.restrict(p.space.decode(v)))
    # The support of X and the verified physical source are invariant under
    # the Sylvester map. Project after each metric and matrix application to
    # suppress roundoff in the null block; the metric on ran(mask) stays SPD.
    mt=perf_counter()
    metric=p.metric("product")
    def pre(z):return mask(metric(z))
    def apply(z):return mask(p.apply(z))
    t=perf_counter()
    v,count,stop=_solver(apply,b,pre,"pcg",rtol,1e-12,budget)
    fallback=stop==-1
    if fallback:
        v,extra,stop=_solver(apply,b,None,"lsmr",rtol,1e-12,budget)
        count+=extra
    solve_t=perf_counter()-t
    f=support.restrict(p.space.decode(v))
    # In this complete frame the unmasked full residual is also a useful
    # independent check on source compatibility and preservation of range.
    resid=tn.add(tn.add(mpo.multiply(x,f),mpo.multiply(f,x)),rhs,beta=-1.)
    full=tn.norm(resid)
    prest=float(np.linalg.norm(apply(v)-b))
    bnorm=float(np.linalg.norm(b))
    return f,dict(iterations=count,stop=stop,linear_method="occupied_lsmr_after_curvature_loss" if fallback else "occupied_product_pcg",
                  requested_metric="product",dense_range=False,range_policy="full_frame_occupied_congruence",
                  status="converged" if max(prest,full)<=max(1e-12,rtol*bnorm)*1.0001+1e-13 else "residual_above_tolerance",
                  dimension=p.space.dimension,frame_setup_seconds=p.space.setup_seconds,
                  system_setup_seconds=mt-setup,metric_setup_seconds=t-mt,solve_seconds=solve_t,
                  matvecs=p.matvecs,matvec_seconds=p.action_seconds,peak_measured_bond=max(p.work_bond,resid.bond_dimension()),
                  curvature_failure=fallback,projected_residual_abs=prest,full_residual_abs=full,projected_rhs_norm=bnorm)
