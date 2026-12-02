"""All-contraction matched evolution on an explicitly verified smooth support."""
from dataclasses import dataclass, replace
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn, mpo
from cp_accuracy_refinement import hermitian_round
from ..davidson_mpo import davidson_force_mpo
from ..adaptive_stabilized.witness import _coefficients
from .projected_solver import projected_force, make_space
from .dark_force import occupied_force
from .tensor_charge import charge_round, projector, on_support_lower, opnorm_upper, diagonal_bounds


def thin(a):
    return tn.compress(a,a.bond_dimension(),tolerance=1e-13)[0]


def times(a,b):
    return thin(mpo.multiply(a,b))


def product(a):
    return times(a,mpo.adjoint(a))


@dataclass(frozen=True)
class Options:
    arm:str
    chi:int=4
    chi_h:int=6
    work:int=12
    force_tol:float=1e-6
    local_tol:float=1e-4
    maxiter:int=40
    adaptive:bool=True
    active:bool=True
    restart:bool=True
    max_rejects:int=4
    min_step:float=1e-5
    witness_solver:str="davidson"
    max_attempts:int=1000


@dataclass(frozen=True)
class Pair:
    t:float
    x:object
    h:object


class SmoothSupport:
    """The propagation only proceeds on a certified full-rank occupied support."""
    def __init__(self,n,kind,P,C=None):
        self.n,self.kind,self.P,self.C=n,kind,P,C
        self.legacy_guard=False
        self.dark_pcg=True
        self.refresh_seed=False
        self.whitening_norm=opnorm_upper(C) if C is not None else None

    def restrict(self,a):
        if self.kind=="full": return a
        return times(times(self.P,a),self.P)

    def round(self,a,bond,unit=False):
        if self.kind=="odd": return charge_round(a,bond,unit)
        return hermitian_round(self.restrict(a),bond,normalize=unit)

    def lower(self,x):
        if self.kind=="odd":
            return on_support_lower(x,self.P) if self.legacy_guard else max(on_support_lower(x,self.P),diagonal_bounds(x)[0])
        # A seed-derived whitening with C† X C >= (1-eta) P proves positive
        # inertia on the occupied space. No physical reference enters this test.
        C=self.C
        normC=self.whitening_norm
        best=-np.inf
        # C†XC differs from C†PXP C by at most ||C||² ||X-PXP||_F.
        support_error=self.leak(x) if self.kind=="dark" else 0.
        for i in range(4 if self.refresh_seed and self.kind=="full" else 1):
            a=mpo.multiply(mpo.adjoint(C),x)
            a,e1=tn.compress(a,a.bond_dimension())
            whitened=mpo.multiply(a,C)
            whitened,e2=tn.compress(whitened,whitened.bond_dimension())
            deviation=(opnorm_upper(tn.add(whitened,self.P,beta=-1.))
                       +normC*e1["discarded_bound"]+e2["discarded_bound"])
            best=max(best,float((1-deviation)/normC**2-support_error))
            if best>0 or i==3 or not self.refresh_seed:
                break
            # Numerical Newton correction to this certificate only. Verify the
            # candidate afresh, whether or not it improves the condition number.
            update=tn.add(self.P,whitened,alpha=1.5,beta=-.5)
            C=tn.compress(mpo.multiply(C,update),2*self.C.bond_dimension())[0]
            # A refreshed column whitening need not be Hermitian.
            normC=tn.norm(C)
        return best

    def leak(self,x):
        if self.kind=="full":return 0.
        return tn.distance(x,mpo.multiply(mpo.multiply(self.P,x),self.P))


def uniform_pair(n):
    p=projector(n)
    c=2.**(-(n-1)/2)
    return Pair(0.,tn.scale(p,c),tn.scale(p,np.sqrt(c))),SmoothSupport(n,"odd",p)


def _ambient(x,rhs,cfg,lower,rtol,budget,support):
    # CG acts in supp(X) on both legs; the product marginal on a general
    # nonlocal dark support does not commute with its projector.
    start=perf_counter()
    mean=mpo.trace(x).real/2**x.n
    b=tn.scale(rhs,1/mean)
    coeff=tn.scale(x,1/mean)
    W=mpo.product_preconditioner(x)
    peak=[rhs.bond_dimension()]
    def seen(m):
        peak[0]=max(peak[0],m.bond_dimension())
        return m
    def cut(m):
        return seen(thin(support.restrict(tn.compress(seen(m),cfg.work)[0])))
    def pre(v):
        return cut(mpo.apply_preconditioner(v,W,cfg.work))
    def combine(a,d,w):
        return cut(tn.add(a,d,beta=w))
    calls=[]
    def apply(v):
        t=perf_counter()
        av=cut(tn.add(seen(mpo.multiply(coeff,v)),seen(mpo.multiply(v,coeff))))
        calls.append(perf_counter()-t)
        return av
    def resid(v):
        return combine(b,apply(v),-1.)
    f,info=mpo.restarted_pcg(tn.scale(x,0.),resid,apply,pre,combine,tn.overlap,tn.norm,
                             tn.norm(b),rtol,budget)
    exact_image=tn.add(seen(mpo.multiply(x,f)),seen(mpo.multiply(f,x)))
    err=tn.norm(seen(tn.add(exact_image,rhs,beta=-1.)))
    size=tn.norm(rhs)
    setup=perf_counter()
    space=make_space(x,"odd" if support.kind=="odd" else "none")
    k=space.project(f)
    k=thin(support.restrict(k))
    return k,dict(iterations=info["iterations"],linear_method="ambient_product_pcg",
                  status="converged" if err<=max(1e-12,rtol*size)*1.0001 else "residual_above_tolerance",
                  full_residual_abs=err,rhs_norm=size,curvature_failure=info["curvature_failure"],
                  peak_measured_bond=max(peak[0],k.bond_dimension()),
                  frame_setup_seconds=perf_counter()-setup,matvecs=len(calls),matvec_seconds=sum(calls),
                  solve_seconds=setup-start)


def force(model,x,support,cfg,width):
    rhs=thin(model.mpo_rhs(times(x,x)))
    low=support.lower(x)
    data=dict(lower=low,root_support=support.leak(x),root_skew=tn.distance(x,mpo.adjoint(x)),source_support_defect=support.leak(rhs),solves=[])
    if data["root_skew"]>1e-10:
        return None,dict(data,status="nonhermitian_stored_root")
    if data["root_support"]>1e-10:
        return None,dict(data,status="unresolved_stored_support")
    if low<=0:
        return None,dict(data,status="positive_support_unverified")
    if tn.norm(rhs)<=1e-14:
        return tn.scale(x,0.),dict(data,status="converged",zero_source=True)
    k=None
    for j in range(2):
        rtol=cfg.force_tol*(.01 if j else 1.)
        budget=cfg.maxiter*(3 if j else 1)
        if cfg.arm=="S-PCG":
            work_cfg=replace(cfg,work=2*cfg.work) if j and not support.legacy_guard else cfg
            trial,info=_ambient(x,rhs,work_cfg,low,rtol,budget,support)
            info["work_cap"]=work_cfg.work
            residual=info["full_residual_abs"]
        else:
            kind="odd" if support.kind=="odd" else "none"
            solver="lsmr" if cfg.arm=="S-II" else "product"
            # Without an explicit dark-constrained tangent frame its K can
            # be singular. Zero-start LSMR preserves the original min-norm gauge.
            bound=None if support.kind=="dark" else low
            trial,info=None,None
            if support.kind=="dark" and solver=="product" and support.dark_pcg:
                trial,info=occupied_force(x,rhs,support,rtol,budget)
            if trial is None:
                trial,info=projected_force(x,rhs,support=kind,solver=solver,positive_lower_bound=bound,
                                           rtol=rtol,maxiter=budget)
            trial=thin(support.restrict(trial))
            residual=info["projected_residual_abs"]
        radial=tn.overlap(x,trial).real
        trial=thin(tn.add(trial,x,beta=-radial))
        info["radial_removed"]=radial
        info.update(rtol=rtol,budget=budget,displacement=width*tn.norm(trial),
                    used_support_defect=support.leak(trial))
        data["solves"].append(info)
        if k is not None:
            info["refined_step_difference"]=width*tn.distance(k,trial)
        k=trial
        # The restricted Sylvester gap is at least 2*lower for uniform odd
        # and full supports. We do not assume the same gap in the dark post-mask frame.
        gap_bound=None if (cfg.arm!="S-PCG" and support.kind=="dark" and info.get("range_policy")!="full_frame_occupied_congruence") else width*residual/(2*low)
        info["range_step_error_bound"]=gap_bound
        good=(info["status"]=="converged" and info["displacement"]<=.15
              and (gap_bound is None or gap_bound<=.2*cfg.local_tol))
        if good and (not j or info["refined_step_difference"]<=.2*cfg.local_tol):
            return k,dict(data,status="converged")
    return None,dict(data,status="force_unresolved")


def _poly(x,support,cap):
    radius=opnorm_upper(x)
    co=_coefficients(32)
    z=tn.scale(x,1/max(radius,1e-30))
    prev=tn.scale(x,0.)
    cur=prev
    for c in co[:0:-1]:
        nxt=tn.add(tn.add(times(z,cur),prev,alpha=2.,beta=-1.),support.P,beta=c)
        prev,cur=cur,support.round(nxt,cap)
    val=tn.add(tn.add(times(z,cur),prev,beta=-1.),support.P,
               beta=co[0]-np.polynomial.chebyshev.chebval(0.,co))
    return support.round(tn.scale(val,np.sqrt(radius)),cap)


def witness(raw,old,support,cfg):
    def dist(h):return tn.distance(raw,product(h))
    h=old
    initial=dist(old)
    w=initial
    accepted=[]
    solves=[]
    restarted=False
    for _ in range(3):
        if w<=max(1e-10,.1*cfg.local_tol):break
        residual=thin(tn.add(raw,product(h),beta=-1.))
        if cfg.witness_solver=="davidson":
            dh,audit=davidson_force_mpo(h,residual,work_bond=cfg.work,rtol=1e-6,maxiter=8,space=4,degree=2)
        elif cfg.witness_solver=="projected":
            kind="odd" if support.kind=="odd" else "none"
            low=support.lower(h) if support.kind!="dark" else 0.
            dh,audit=projected_force(h,residual,support=kind,solver="product",
                                     positive_lower_bound=max(0.,low),rtol=1e-6,maxiter=8)
        else:
            raise ValueError("unknown witness solver")
        solves.append(dict(iterations=audit["iterations"],status=audit["status"],
                           solver=cfg.witness_solver,linear_method=audit.get("linear_method",cfg.witness_solver)))
        for eta in (1.,.5,.25,.125):
            candidate=support.round(tn.add(h,dh,beta=eta),cfg.chi_h)
            value=dist(candidate)
            if value<w*(1-1e-12):
                h,w=candidate,value
                accepted.append(eta)
                break
        else:
            if cfg.restart and not restarted:
                seed=_poly(raw,support,cfg.chi_h)
                restart_w=dist(seed)
                restarted=True
                if restart_w<w:
                    h,w=seed,restart_w
                    continue
            break
    low=support.lower(raw)
    audit=dict(initial=initial,w=w,lower=low,iterations=sum(s["iterations"] for s in solves),solves=solves,
               accepted_lengths=accepted,restart=restarted,repair=False,ok=True)
    if low>0 or not cfg.active:
        return raw,h,audit
    # A loose upper bound does not establish negativity. To recover a usable
    # positive support certificate try a guarded factor product.
    pos=support.round(product(h),cfg.chi,True)
    move=tn.distance(raw,pos)
    density_bound=(tn.norm(pos)+tn.norm(raw))*move
    out_w=tn.distance(pos,product(h))
    if support.lower(pos)>0 and out_w<w-1e-12 and density_bound<=min(.01,4*cfg.local_tol) and support.leak(pos)<1e-10:
        return pos,h,dict(audit,repair=True,w=out_w,trace_displacement_upper=density_bound)
    return raw,h,dict(audit,ok=False,trace_displacement_upper=density_bound)


def advance(model,pair,width,support,cfg):
    logs=[]
    mid=pair.x
    trunc=0.
    for frac in (.5,1.):
        length=width*frac
        k,info=force(model,mid,support,cfg,length)
        logs.append(info)
        if k is None:return None,dict(stages=logs,reason=info["status"])
        trial=tn.add(pair.x,k,beta=length)
        mid=support.round(trial,cfg.chi,True)
        loss=tn.distance(mid,tn.scale(trial,1/tn.norm(trial)))
        trunc=max(loss,trunc)
        info.update(truncation=loss,post_support=support.leak(mid),hermiticity=tn.distance(mid,mpo.adjoint(mid)),
                    trace_drift=abs(tn.norm(mid)**2-1))
        if info["post_support"]>1e-10:
            return None,dict(stages=logs,reason="unresolved_stored_support")
    root,h,fit=witness(mid,pair.h,support,cfg)
    audit=dict(stages=logs,witness=fit,root_truncation=trunc)
    if not fit["ok"]:return None,dict(audit,reason="witness_guard")
    return Pair(pair.t+width,root,h),audit


def evolve(model,pair,times,support,cfg):
    """Yields accepted and rejected attempts; observers cannot enter the numerical update."""
    h=times[1]-times[0]
    yield dict(kind="initial",time=pair.t,observation=True),pair
    attempts=0
    for target in times[1:]:
        reject=0
        while pair.t<target:
            if attempts>=cfg.max_attempts:
                yield dict(kind="failed",time=pair.t,requested=float(times[-1]),reason="attempt_budget",observation=False),pair
                return
            attempts+=1
            remain=target-pair.t
            dt=min(h,remain)
            if abs(remain-dt)<8*np.finfo(float).eps*max(1.,target):dt=remain
            logs=[]
            coarse,a=advance(model,pair,dt,support,cfg)
            logs.append(a)
            candidate=coarse
            estimate=0.
            if coarse is not None and cfg.adaptive:
                candidate=pair
                for _ in range(2):
                    candidate,a=advance(model,candidate,dt/2,support,cfg)
                    logs.append(a)
                    if candidate is None:break
                if candidate is not None:
                    delta=tn.distance(coarse.x,candidate.x)
                    discontinuous=any(l["witness"]["repair"] or l["root_truncation"]>1e-10 for l in logs)
                    estimate=delta if discontinuous else delta/3
            ok=candidate is not None and estimate<=cfg.local_tol
            rec=dict(kind="accepted" if ok else "rejected",start=pair.t,width=dt,
                     time=pair.t+dt if ok else pair.t,observation=False,estimate=estimate,paths=logs)
            if ok:
                end=target if dt==remain else pair.t+dt
                pair=replace(candidate,t=end)
                rec.update(time=end,observation=end==target)
                h=min(2*dt, dt*.9*(cfg.local_tol/max(estimate,1e-30))**(1/3)) if cfg.adaptive else times[1]-times[0]
                reject=0
            else:
                h=dt/2
                reject+=1
                rec["reason"]=logs[-1].get("reason","step_discrepancy")
            yield rec,pair
            if not ok and (reject>=cfg.max_rejects or h<cfg.min_step or not cfg.adaptive):
                yield dict(kind="failed",time=pair.t,requested=float(times[-1]),reason=rec["reason"],observation=False),pair
                return
