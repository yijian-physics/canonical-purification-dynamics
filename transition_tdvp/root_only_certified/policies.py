"""Factor and retraction policies for dense validation. All inputs are numerical."""
from dataclasses import replace
import numpy as np
from factor_tdvp.tangent_solver import matrix
from ..adaptive_stabilized import controller as c
from ..adaptive_stabilized.witness import fit_guard,polynomial_seed
from ..davidson import herm


class Retraction(c.Structure):
    def __init__(self,n,support,lazy=False):
        super().__init__(n,support)
        self.lazy=lazy

    def retract(self,a,chi,style):
        if not self.lazy or style!="polar":return super().retract(a,chi,style)
        trial,rec=super().retract(a,chi,"hermitian")
        if rec["negative_norm"]<=1e-12:
            return trial,dict(rec,lazy_absolute_applied=False)
        out,rec=super().retract(a,chi,"polar")
        return out,dict(rec,lazy_absolute_applied=True)


def invariant_probe(model,trial,dt):
    x=matrix(trial)
    if getattr(model,"alpha",None) is not None and hasattr(model,"generator"):
        ix=c.odd_mask(model.n)
        if np.linalg.norm(x[~ix,:])+np.linalg.norm(x[:,~ix])<=1e-13 and np.linalg.eigvalsh(x[np.ix_(ix,ix)])[0]>1e-11:
            return dict(trigger=False,reason="verified_full_odd_support")
    if np.linalg.eigvalsh(x)[0]>1e-11:
        return dict(trigger=False,reason="verified_full_support")
    return c.opening_probe(model,trial,dt=dt)


def density_factor(raw,old,chi,structure,iterations=3):
    """Damped Gauss–Newton for H^4-Xtrial² on a Hermitian dense factor.

    The fourth-power Fréchet derivative in H's eigenbasis has four monomials.
    Start from the better of a density-informed positive seed and the incoming
    factor. Every proposed factor is recompressed before evaluating the cost.
    """
    target=herm(raw@raw)
    def store(h):return matrix(structure.store(herm(h),chi))
    def residual(h):
        y=h@h
        return herm(y@y-target)
    seed=store(polynomial_seed(polynomial_seed(target,degree=8),degree=8))
    h=min((old,seed),key=lambda v:np.linalg.norm(residual(v)))
    history=[float(np.linalg.norm(residual(h)))]
    for _ in range(iterations):
        eig,u=np.linalg.eigh(h)
        a,b=eig[:,None],eig[None,:]
        denom=(a+b)*(a*a+b*b)
        rhs=u.conj().T@(-residual(h))@u
        inc=np.divide(rhs,denom,out=np.zeros_like(rhs),where=np.abs(denom)>1e-11*max(1e-15,np.max(abs(denom))))
        direction=herm(u@inc@u.conj().T)
        for eta in (1.,.5,.25,.125,.0625):
            proposal=store(h+eta*direction)
            score=float(np.linalg.norm(residual(proposal)))
            if score<history[-1]*(1-1e-12):
                h=proposal
                history.append(score)
                break
        else:break
    return h,history


def finish_policy(name):
    if name=="full":return None
    def finish(cp,width,cfg,structure,tol,trial,path):
        raw=matrix(trial)
        neg=c.negativity(raw)
        old=None if cp.h is None else matrix(cp.h)
        root=trial
        factor=cp.h
        fresh=neg<=max(1e-12,.1*tol)
        audit=dict(mode=name,negative_before=neg,negative_after=neg,needs_retry=False,
                   repair_accepted=False,fits=0,sign_source="dense_spectrum")
        if name=="none" or (name=="lazy" and fresh):
            if name=="none":
                factor=None
                audit["needs_retry"]=not fresh
            audit["repair_status"]="unfitted"
        elif name in ("absolute","density") and not fresh:
            if name=="absolute":
                out,retraction=structure.retract(raw,cp.chi_x,"abs")
                audit["absolute_retraction"]=retraction
            else:
                fitted,history=density_factor(raw,old,cp.chi_h,structure)
                factor=structure.store(fitted,cp.chi_h)
                out=structure.store(fitted@fitted,cp.chi_x,True)
                audit.update(density_fit_history=history,fits=1)
            y=matrix(out)
            disp=c.trace_norm(y@y-raw@raw)
            ok=(c.negativity(y)<neg and c.negativity(y)<=max(1e-12,.1*tol) and
                disp<=min(.01,4*tol)+1e-13 and structure.forbidden(y)<=structure.forbidden(raw)+1e-12)
            audit.update(repair_accepted=bool(ok),needs_retry=not ok,density_displacement=disp)
            if ok:root=out
        elif name in ("absolute","density") and fresh:
            audit["repair_status"]="sign_sufficient"
        else:
            if old is None:old=polynomial_seed(raw)
            limit=1 if name=="newton1" else 3
            y,h,details=fit_guard(raw,old,cp.chi_x,cp.chi_h,tol=tol,solver=cfg.witness_solver,
                mode="passive" if name=="passive" else "active",restart=name not in ("newton1","no_restart"),
                retract=lambda a,k:matrix(structure.store(a,k)),forbidden=structure.forbidden,
                updates=limit,maxiter=cfg.maxiter,rtol=cfg.force_rtol)
            if details["repair_accepted"]:root=structure.store(y,cp.chi_x,True)
            factor=structure.store(h,cp.chi_h)
            audit.update(details,fits=1)
        y=matrix(root)
        hn=None if factor is None else matrix(factor)
        distance=None if hn is None else c.norm(y-hn@hn.conj().T)
        if audit["repair_accepted"]:
            # Re-audit the actual normalized, stored root after the last cut.
            if (c.negativity(y)>=neg or c.trace_norm(y@y-raw@raw)>min(.01,4*tol)+1e-12
                or structure.forbidden(y)>structure.forbidden(raw)+1e-12 or
                (audit.get("fitted_distance") is not None and distance>=audit["fitted_distance"]-1e-12)):
                audit["needs_retry"]=True
        if audit["needs_retry"]:path["reasons"].append("witness_guard")
        if c.norm(y-structure.project(y))>1e-10 or (hn is not None and c.norm(hn-structure.project(hn))>1e-10):
            path["reasons"].append("unresolved_stored_pair_support")
        path.update(witness=audit,witness_distance=distance,repair=audit["repair_accepted"],
                    post_repair_negative=c.negativity(y),post_repair_forbidden=structure.forbidden(y))
        return replace(cp,time=cp.time+width,x=root,h=factor),path,None
    return finish
