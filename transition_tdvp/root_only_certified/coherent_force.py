"""Matched numerical Sylvester forces with verified original-equation residuals."""
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn,mpo
from ..spcg_galerkin_scaling.projected_solver import Problem,_solver
from .coherent_algebra import multiply,compact


def stage_force(x,model,support,conditioner,low,width,config,prior=None):
    start=perf_counter()
    raw=model.mpo_rhs(multiply(x,x))
    rhs,compress=tn.compress(raw,min(raw.bond_dimension(),config.work),tolerance=1e-14)
    source_allow=compress["discarded_bound"]
    p=Problem(x,rhs,"none",1e-12)
    size=tn.norm(rhs)
    complete=p.space.dimension==4**x.n
    if support.dark and not complete:
        return None,None,dict(ok=False,reason="incomplete_dark_frame",dimension=p.space.dimension)
    original_tol=max(2e-12,min(config.force_tol*size,.2*config.local_tol*(2*low)/width))
    solve_tol=max(1e-13,.5*original_tol/max(size,1e-16))
    weights=mpo.product_preconditioner(x) if config.metric=="product" and config.arm=="S-PCG" else None
    W=multiply(conditioner,mpo.adjoint(conditioner)) if config.metric=="whitening" else None
    peak=max(raw.bond_dimension(),rhs.bond_dimension())
    def cut(y):return tn.compress(y,config.work,tolerance=1e-14)[0]
    def congr(v):
        if W is not None:
            wy=multiply(W,v)
            return cut(tn.add(wy,multiply(v,W),alpha=.25,beta=.25))
        if weights is not None:return mpo.apply_preconditioner(v,weights,config.work)
        return v
    def image(y):
        return tn.add(multiply(x,y),multiply(y,x))
    b=support.restrict(rhs)
    source_leak=tn.distance(rhs,b)
    if config.arm=="S-PCG":
        initial=support.restrict(prior) if prior is not None else tn.scale(x,0.)
        def apply(v):return cut(support.restrict(image(v)))
        def pre(v):return cut(support.restrict(congr(v)))
        def add(a,b,z):return cut(tn.add(a,b,beta=z))
        f,e=mpo.restarted_pcg(initial,lambda v:add(b,apply(v),-1.),apply,pre,add,tn.overlap,tn.norm,
                              max(size,1e-16),solve_tol,config.maxiter,restart_every=32)
        iterations=e["iterations"];stop=-1 if e["curvature_failure"] else 0
        f=support.restrict(f)
        k=p.space.project(f)
        policy="ambient_pcg"
    else:
        bvec=p.space.encode(b)
        def mask(v):
            return p.space.encode(support.restrict(p.space.decode(v))) if support.dark else v
        invariant=support.dark and config.range_mode=="invariant"
        if invariant:
            # The complete frame is an isometry onto all Hermitian operators.
            # S_(PXP) maps the exact initial range into itself, as does the
            # sandwiched positive metric. Recheck the original X at exit.
            from ..projected import _LEFT
            p.ops=[np.einsum("asb,ist->aitb",core,_LEFT) for core in support.projected_exact(x).tensors]
            bvec=p.space.encode(support.projected_exact(rhs))
        def apply(v):
            out=p.apply(v)
            return mask(out) if support.dark and not invariant else out
        if W is not None:
            def pre(v):
                y=p.space.decode(v)
                return mask(p.space.encode(congr(y)))
        else:
            base_metric=p.metric(config.metric)
            def pre(v):return mask(base_metric(v))
        g0=mask(p.space.encode(prior)) if prior is not None else np.zeros_like(bvec)
        src=bvec-apply(g0) if prior is not None else bvec
        correction,iterations,stop=_solver(apply,src,pre,"pcg",min(.5,solve_tol*size/max(np.linalg.norm(src),1e-16)),1e-13,config.maxiter)
        f=compact(p.space.decode(mask(g0+correction)))
        k=f
        policy=("invariant_range_pcg" if invariant else "occupied_projected_pcg") if support.dark else "projected_pcg"
    residual=tn.add(image(f),rhs,beta=-1.)
    peak=max(peak,residual.bond_dimension(),p.work_bond,k.bond_dimension())
    full=tn.norm(residual)+source_allow
    proj=np.linalg.norm(p.space.encode(support.projected_exact(residual)))+source_allow
    er=full if config.arm=="S-PCG" else proj
    radial=float(tn.overlap(x,k).real)
    k=compact(tn.add(k,x,beta=-radial))
    leak=support.leak(k)
    info=dict(ok=bool(stop!=-1 and er<=original_tol and width*tn.norm(k)<=.2 and leak<=1e-8*max(1.,tn.norm(k))),
              dimension=p.space.dimension,full_frame=complete,method=policy,metric=config.metric,iterations=iterations,
              curvature_failure=stop==-1,full_residual=full,projected_residual=proj,original_tolerance=original_tol,
              forward_step_bound=width*er/(2*low),velocity_norm=tn.norm(k),radial=radial,source_allow=source_allow,
              source_leak=source_leak,used_leak=leak,work_bond=peak,seconds=perf_counter()-start)
    if not info["ok"]:info["reason"]="force_budget" if er>original_tol or stop==-1 else "stage_displacement_or_leak"
    return k if info["ok"] else None,f if info["ok"] else None,info
