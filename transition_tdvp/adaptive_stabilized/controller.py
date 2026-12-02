"""Transactional finite-chain root-only TDVP. Scoring is external to this module."""
from dataclasses import dataclass, replace
from functools import cached_property
import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from transition_tdvp.coherent import _spin_at, _CREATE
from transition_tdvp.davidson import davidson_force, herm
from transition_tdvp.evolution import psd_root, retracted
from transition_tdvp.exact_solver_comparison.diagnostics import odd_mask, odd_operator_retract, parity_retract
from transition_tdvp.exact_solver_comparison.solvers import exact_ambient_force, exact_projected_force
from transition_tdvp.exact_solver_comparison.trajectory import compact
from transition_tdvp.method_a import preconditioned_force
from transition_tdvp.projected import projected_force
from transition_tdvp.rank_opening import confirm_opening, opening_probe, opening_step
from .witness import fit_guard
from .charge_basis import sparse_real_basis


@dataclass(frozen=True)
class Config:
    backend: str = "pcg"
    chi_x: int = 4
    chi_h: int = 4
    support: str = "none"
    retraction: str = "polar"
    adaptive: bool = True
    active: bool = True
    witness_mode: str = "auto"       # auto: active or passive according to active
    witness_solver: str = "davidson"
    restart: bool = True
    policy: str = "linked"
    restrict_force: bool = True
    force_check: bool = True
    projected_exact_fallback: bool = False   # labeled dense Galerkin diagnostic
    bridge: bool = True
    seed_time: float = 0.            # optional identical single-channel preparation interval
    atol: float = 1e-4
    rtol: float = 0.
    force_rtol: float = 1e-7
    maxiter: int = 100
    tight_maxiter: int = 800
    cutoff: float = 1e-12
    h0: float = .2
    h_min: float = 1e-7
    h_max: float = float("inf")
    max_rejects: int = 16           # consecutive rejections from one checkpoint
    max_attempts: int = 4000
    chi_max: int = None
    chi_h_max: int = None
    bond_tolerance: float = None   # default 8 * local tolerance
    common_radial: bool = True

    def __post_init__(self):
        if self.backend not in ("pcg","davidson","galerkin","exact","exact_projected"):
            raise ValueError("unknown force backend")
        if self.support not in ("none","odd","odd_diagonal","diagonal","dark"):
            raise ValueError("unknown support")
        if self.retraction not in ("polar","hermitian","abs","positive_part"):
            raise ValueError("unknown retraction")
        if self.witness_mode not in ("auto","active","passive","off"):
            raise ValueError("unknown witness mode")
        if (not np.isfinite([self.atol,self.rtol,self.h0,self.h_min,self.force_rtol,self.cutoff,self.seed_time]).all()
            or self.atol < 0 or self.rtol < 0 or self.atol+self.rtol <= 0
            or not 0 < self.h_min <= self.h0 or not self.h_max >= self.h_min or self.seed_time < 0
            or not 0 < self.force_rtol < 1 or not 0 < self.cutoff < 1):
            raise ValueError("invalid tolerances or time step")
        counts=(self.chi_x,self.chi_h,self.maxiter,self.tight_maxiter,self.max_attempts,self.max_rejects)
        if any(int(i)!=i or i<1 for i in counts):
            raise ValueError("positive integer budgets and bonds required")
        if any(m is not None and (int(m)!=m or m<v) for m,v in
               ((self.chi_max,self.chi_x),(self.chi_h_max,self.chi_h))):
            raise ValueError("maximum bond smaller than initial bond")
        if self.bond_tolerance is not None and not self.bond_tolerance>0:
            raise ValueError("positive truncation budget required")

    @property
    def mode(self):
        return ("active" if self.active else "passive") if self.witness_mode=="auto" else self.witness_mode


@dataclass(frozen=True)
class Checkpoint:
    time: float
    x: object
    h: object
    chi_x: int
    chi_h: int
    accepted: int = 0
    local_error_sum: float = 0.


def norm(x):
    return float(np.linalg.norm(x))


def negativity(x):
    return norm(np.minimum(np.linalg.eigvalsh(herm(x)),0))


def trace_norm(x):
    return float(np.sum(abs(np.linalg.eigvalsh(herm(x)))))


class Structure:
    """Known invariant support only. Dark projection and subsequent audit are dense."""
    def __init__(self,n,kind):
        self.n,self.kind=n,kind

    @cached_property
    def projector(self):
        if self.kind in ("odd","odd_diagonal"):
            return np.diag(odd_mask(self.n).astype(float))
        if self.kind=="dark":
            c=sum((-1.)**j*_spin_at(self.n,j,_CREATE,True) for j in range(self.n))/np.sqrt(self.n)
            return herm(np.eye(2**self.n)-(c@c.conj().T).toarray())
        return None

    def project(self,a):
        if self.kind in ("odd","odd_diagonal"):
            mask=odd_mask(self.n)
            a=mask[:,None]*a*mask
        elif self.kind=="dark":
            a=self.projector@a@self.projector
        if self.kind in ("diagonal","odd_diagonal"):
            a=np.diag(np.diag(a))
        return herm(a)

    def forbidden(self,a):
        if self.kind in ("odd","odd_diagonal"):
            return (norm(a[~odd_mask(self.n),:])/max(norm(a),1e-300))**2
        if self.kind=="dark":
            return (norm(a-self.projector@a)/max(norm(a),1e-300))**2
        return 0.

    def store(self,a,chi,normalize=False):
        a=herm(a)
        if norm(a)==0 and not normalize:
            return matrix_to_mpo(a,self.n,chi)
        if self.kind=="odd":
            # An exactly diagonal input permits the cheaper identical charge blocks.
            if np.count_nonzero(a)==np.count_nonzero(np.diagonal(a)):
                return parity_retract(a,chi,normalize=normalize)[0]
            if self.n >= 8:
                return odd_operator_retract(a,chi,normalize=normalize,real_basis=sparse_real_basis)[0]
            return odd_operator_retract(a,chi,normalize=normalize)[0]
        if self.kind=="odd_diagonal":
            return parity_retract(a,chi,normalize=normalize)[0]
        return retracted(matrix_to_mpo(self.project(a),self.n),chi,normalize)

    def retract(self,a,chi,style):
        a=herm(a)
        constrained=self.project(a)
        size=norm(constrained)
        if size<1e-14:
            raise ArithmeticError("trial has no resolvable allowed component")
        work=constrained
        precompression=0.
        if style=="polar":
            first=matrix(self.store(work,chi))
            precompression=norm(first-work)
            work=first/max(norm(first),1e-300)
        if style in ("polar","abs","positive_part"):
            s,u=np.linalg.eigh(work)
            positive=(u*(np.maximum(s,0.) if style=="positive_part" else abs(s)))@u.conj().T
            branch_move=norm(positive-work)
            branch_density=trace_norm(positive@positive-work@work)
            work=herm(positive)
        else:
            branch_move=branch_density=0.
        result=self.store(work,chi)
        unscaled=matrix(result)
        length=norm(unscaled)
        if length < 1e-14:
            raise ArithmeticError("truncation removed trial")
        result.tensors[-1]=result.tensors[-1]/length
        out=unscaled/length
        return result,dict(raw_forbidden=self.forbidden(a),projection_move=norm(a-constrained),
                           support_defect=norm(out-self.project(out)),forbidden=self.forbidden(out),
                           offdiagonal=norm(out-np.diag(np.diagonal(out))),
                           truncation=norm(unscaled-work),first_truncation=precompression,
                           normalization=abs(1.-length),branch_move=branch_move,
                           branch_density_move=branch_density,negative_norm=negativity(out),
                           bond=int(result.bond_dimension()))


def initial(model,cfg,structure):
    raw=psd_root(model.initial_density)
    x=structure.store(raw,cfg.chi_x,True)
    h=structure.store(psd_root(raw),cfg.chi_h)
    return Checkpoint(0.,x,h,cfg.chi_x,cfg.chi_h)


def _range_audit(a,b,cutoff):
    eig,u=np.linalg.eigh(a)
    sums=np.abs(eig[:,None]+eig)
    threshold=cutoff*float(sums.max())
    keep=sums>threshold
    source=u.conj().T@b@u
    signs=(eig[:,None]*eig<0)&(abs(eig[:,None])>threshold)&(abs(eig)>threshold)
    return dict(denominator_cutoff=threshold,minimum_eigenvalue=float(eig.min()),
                smallest_retained=float(sums[keep].min()) if np.any(keep) else None,
                null_source=norm(source[~keep]),opposite_sign_null_source=norm(source[~keep&signs]),
                discarded=int(np.sum(~keep)))


def _one_force(stage,a,rhs,backend,structure,cfg,rtol,budget):
    if backend=="pcg":
        f,info=preconditioned_force(stage,rhs,rtol=rtol,maxiter=budget)
        v=matrix(f)
    elif backend=="davidson":
        v,info=davidson_force(a,rhs,rtol=rtol,maxiter=budget)
    elif backend=="galerkin":
        f,info=projected_force(stage,matrix_to_mpo(rhs,stage.n),rtol=rtol,maxiter=budget)
        v=matrix(f)
    elif backend=="exact_projected":
        v,info=exact_projected_force(stage,rhs,cutoff=cfg.cutoff)
    else:
        v,info=exact_ambient_force(a,rhs,cutoff=cfg.cutoff)
    projected=backend in ("galerkin","exact_projected")
    res=herm(a@v+v@a-rhs)
    if cfg.restrict_force:
        before=structure.project(v)
    else:
        before=v
    if projected:
        k=before
    else:
        k=matrix(tn.tangent_project_two(stage,matrix_to_mpo(before,stage.n)))
    radial=float(np.vdot(a,k).real) if (cfg.common_radial or not projected) else 0.
    k=herm(k-radial*a)
    tangent_forbidden=structure.forbidden(k)
    if cfg.restrict_force:
        k=structure.project(k)
    info=compact(info)
    info.update(backend=backend,rtol=rtol,budget=budget,radial_removed=radial,
                force_norm=norm(v),used_norm=norm(k),force_forbidden=structure.forbidden(v),
                tangent_forbidden=tangent_forbidden,used_forbidden=structure.forbidden(k),
                full_residual_abs=norm(res),rhs_norm=norm(rhs),
                used_ambient_residual_abs=norm(a@k+k@a-rhs))
    if not projected:
        # This residual is that of the *unprojected inverse* tested on tangent directions.
        info["projected_residual_abs"]=norm(matrix(tn.tangent_project_two(stage,matrix_to_mpo(res,stage.n)))) if norm(res)>1e-14 else norm(res)
        info["projected_residual_roundoff_bound"]=bool(norm(res)<=1e-14)
    return k,info


def force(model,stage,h,cfg,structure,tol):
    a=herm(matrix(stage))
    raw=herm(model.rhs(a@a))
    rhs=structure.project(raw) if cfg.restrict_force else raw
    audit=_range_audit(a,rhs,cfg.cutoff)
    backend=cfg.backend
    if backend=="pcg" and cfg.force_check and audit["minimum_eigenvalue"] < -1e-12:
        backend="davidson"  # CG requires a positive operator on its working range.
    k,info=_one_force(stage,a,rhs,backend,structure,cfg,cfg.force_rtol,cfg.maxiter)
    info["displacement"]=h*norm(k)
    evidence=dict(range=audit,source_support_defect=norm(raw-structure.project(raw)),
                  desired_backend=cfg.backend,solves=[info],tightened=False,reliable=True)
    projected=backend in ("galerkin","exact_projected")
    unresolved=info["status"]!="converged"
    # The ambient spectral gap only bounds an ambient compatible residual. It is never
    # used as a Galerkin gap or as a global integration error estimate.
    gap=audit["smallest_retained"]
    estimate=(h*info["full_residual_abs"]/gap if gap and not projected else 0.)
    flagged=unresolved or h*norm(k)>.15 or estimate>.2*tol
    exact=backend in ("exact","exact_projected")
    if cfg.force_check and flagged and not exact:
        evidence["tightened"]=True
        budgets=[max(cfg.maxiter,min(cfg.tight_maxiter,4*cfg.maxiter)),
                 max(cfg.maxiter,cfg.tight_maxiter)]
        for i,budget in enumerate(budgets):
            rtol=max(1e-13,cfg.force_rtol*10**(-2-i))
            trial,better=_one_force(stage,a,rhs,backend,structure,cfg,rtol,budget)
            delta=h*norm(trial-k)
            better.update(displacement=h*norm(trial),velocity_change=norm(trial-k),step_change=delta)
            evidence["solves"].append(better)
            k,info=trial,better
            # Check the original residual against the public requested budget. The
            # refined solve may miss its *stricter* target and still be adequate.
            residual=info["projected_residual_abs"] if projected else info["full_residual_abs"]
            bsize=info.get("projected_rhs_norm",norm(rhs))
            original_ok=residual<=max(2e-12,1.01*cfg.force_rtol*bsize)
            evidence["reliable"]=bool(original_ok and delta<=max(1e-12,.2*tol))
            if evidence["reliable"]:
                break
    elif cfg.force_check and exact:
        evidence["reliable"]=not unresolved
    if cfg.force_check and not projected and audit["null_source"]>max(2e-12,cfg.force_rtol*norm(rhs)):
        evidence["reliable"]=False
    if (cfg.projected_exact_fallback and backend=="galerkin" and cfg.force_check
            and not evidence["reliable"]):
        # Keep the same Galerkin equation, frame, cutoff and final radial policy.
        # A dense control cannot rescue incompatible discarded projected forcing.
        trial,final=_one_force(stage,a,rhs,"exact_projected",structure,cfg,cfg.force_rtol,0)
        final.update(displacement=h*norm(trial),velocity_change=norm(trial-k))
        evidence["solves"].append(final)
        evidence["dense_projected_fallback"]=True
        evidence["reliable"]=(final["status"]=="converged")
        k,info=trial,final
    evidence.update(used_norm=norm(k),displacement=h*norm(k),status=info["status"])
    return k,evidence


def _interval(model,cp,width,cfg,structure,tol,prepare=False,*,stage_force=None,finish=None,rank_probe=None):
    """One trial, leaving the complete incoming checkpoint untouched."""
    stage_force = force if stage_force is None else stage_force
    rank_probe = opening_probe if rank_probe is None else rank_probe
    x,h=cp.x,cp.h
    a=matrix(x)
    path=dict(start=cp.time,width=width,stages=[],opening_checks=[],opening=False,
              repair=False,root_truncation=0.,reasons=[])
    trial=x
    for stage_index in range(2):
        ktime=cp.time+stage_index*width/2
        probe=rank_probe(model,trial,dt=width/(1+stage_index)) if cfg.bridge else None
        if probe is not None:
            check=dict(stage=stage_index,**probe)
            path["opening_checks"].append(check)
            if probe["trigger"]:
                confirmation=confirm_opening(model,x,width)
                check["confirmation"]=confirmation
                if confirmation["confirmed"]:
                    # Avoid an uncontrolled first cut before the symmetry-resolved retraction.
                    fullbond=4**(model.n//2)
                    opened,seed,event=opening_step(model,x,h,width,fullbond,probe=probe if stage_index==0 else None)
                    raw=matrix(opened)
                    out,ret=structure.retract(raw,cp.chi_x,"hermitian")
                    factor=structure.store(matrix(seed),cp.chi_h) if seed is not None else None
                    hf=matrix(factor) if factor is not None else None
                    path.update(opening=True,opening_stage=stage_index,event=event,
                                retraction=ret,root_truncation=ret["truncation"],
                                raw_negative=negativity(raw),post_opening_negative=ret["negative_norm"],
                                witness_distance=norm(matrix(out)-hf@hf.conj().T) if hf is not None else None)
                    if ret["support_defect"]>1e-10:
                        path["reasons"].append("unresolved_opening_support")
                    factor_defect=norm(hf-structure.project(hf)) if hf is not None else 0.
                    if factor_defect>1e-10:
                        path["opening_factor_support_defect"]=factor_defect
                        path["reasons"].append("unresolved_opening_factor_support")
                    if cfg.mode=="active" and ret["negative_norm"]>max(1e-12,.1*tol):
                        path["reasons"].append("negative_opening_after_storage")
                    return replace(cp,time=cp.time+width,x=out,h=factor),path,None
        if prepare:
            path["reasons"].append("preparation_has_no_confirmed_opening")
            return cp,path,None
        length=width/2 if stage_index==0 else width
        k,fa=stage_force(model,trial,length,cfg,structure,tol)
        stage=dict(time=ktime,force=fa)
        path["stages"].append(stage)
        if not fa["reliable"]:
            path["reasons"].append("unresolved_force")
            return cp,path,None
        trial,ret=structure.retract(a+length*k,cp.chi_x,cfg.retraction)
        stage["retraction"]=ret
        path["root_truncation"]=max(path["root_truncation"],ret["truncation"],ret["first_truncation"])
        if ret["support_defect"]>1e-10:
            path["reasons"].append("unresolved_storage_support")
            return cp,path,None
        if stage_index==0 and cfg.mode=="active" and ret["negative_norm"]>max(1e-12,.1*tol):
            path["reasons"].append("negative_midpoint")
            return cp,path,None
    finalize=_finish_interval if finish is None else finish
    return finalize(cp,width,cfg,structure,tol,trial,path)


def _finish_interval(cp,width,cfg,structure,tol,trial,path):
    h=cp.h
    raw=matrix(trial)
    root,factor,fit=fit_guard(raw,matrix(h),cp.chi_x,cp.chi_h,tol=tol,solver=cfg.witness_solver,
                              mode=cfg.mode,restart=cfg.restart,policy=cfg.policy,
                              retract=lambda a,bond:matrix(structure.store(a,bond)),
                              forbidden=structure.forbidden,maxiter=cfg.maxiter,rtol=cfg.force_rtol)
    # Fitting may return a new gauge. Preserve the actual accepted trial when passive.
    out=structure.store(root,cp.chi_x,True) if fit["repair_accepted"] else trial
    factor=structure.store(factor,cp.chi_h) if cfg.mode!="off" else h
    stored=matrix(out)
    fitted=matrix(factor)
    path.update(witness=fit,repair=fit["repair_accepted"],witness_distance=norm(stored-fitted@fitted.conj().T),
                post_repair_negative=negativity(stored),post_repair_forbidden=structure.forbidden(stored))
    if fit.get("needs_retry"):
        path["reasons"].append("witness_guard")
    if norm(stored-structure.project(stored))>1e-10 or norm(fitted-structure.project(fitted))>1e-10:
        path["reasons"].append("unresolved_stored_pair_support")
    if fit["repair_accepted"]:
        # The final conversion back to MPO must retain the dense proposal's guards.
        path["stored_repair_density_change"]=trace_norm(stored@stored-raw@raw)
        if (negativity(stored)>=fit["negative_before"]-1e-12 or
            path["witness_distance"]>=fit["fitted_distance"]-1e-12 or
            path["stored_repair_density_change"]>fit["density_cap"]+1e-12 or
            structure.forbidden(stored)>structure.forbidden(raw)+1e-12):
            path["reasons"].append("repair_lost_after_storage")
    return replace(cp,time=cp.time+width,x=out,h=factor),path,raw if path["repair"] else None


def _comparison(full,fine,paths,structure,bond_changed):
    u,v=matrix(full.x),matrix(fine.x)
    delta=norm(u-v)
    # A resolved truncation of the unnormalized trial can change the active
    # Schmidt manifold. Do not use the smooth Richardson divisor at such a step.
    cats=lambda ps,key:sum(int(p[key]) for p in ps)
    openings=(cats(paths[:1],"opening"),cats(paths[1:],"opening"))
    repairs=(cats(paths[:1],"repair"),cats(paths[1:],"repair"))
    nonsmooth=(bond_changed or any(openings) or any(repairs)
               or any(p["root_truncation"]>1e-10 for p in paths)
               or any(s["retraction"]["branch_move"]>1e-10 for p in paths for s in p["stages"]))
    return dict(root_difference=delta,density_difference=trace_norm(u@u-v@v),
                negativity_difference=abs(negativity(u)-negativity(v)),
                forbidden_difference=abs(structure.forbidden(u)-structure.forbidden(v)),
                witness_bound_difference=abs(paths[0]["witness_distance"]-paths[-1]["witness_distance"]),
                opening_counts=openings,repair_counts=repairs,event_mismatch=openings[0]!=openings[1] or repairs[0]!=repairs[1],
                smooth=not nonsmooth,divisor=1 if nonsmooth else 3,
                estimate=delta if nonsmooth else delta/3)


def evolve(model,observation_times,config,*,stage_force=None):
    """Yield (record, accepted checkpoint), including each rejected attempt.

    No reference accessor is accepted. Event callbacks and scores belong in the
    consumer. A private raw candidate on an accepted terminal repair is supplied
    for retrospective scoring, and must be removed when serializing.
    """
    times=np.asarray(observation_times,float)
    if (times.ndim!=1 or len(times)<1 or not np.isfinite(times).all() or times[0]<0
            or np.any(np.diff(times)<=0)):
        raise ValueError("expected finite increasing observation times")
    cfg=config
    if cfg.seed_time and (not cfg.bridge or cfg.seed_time not in times or np.any((times>0)&(times<cfg.seed_time))):
        raise ValueError("common opening seed must be the first requested positive time")
    structure=Structure(model.n,cfg.support)
    cp=initial(model,cfg,structure)
    yield dict(kind="initial",time=0.,observation=bool(times[0]==0),chi_x=cp.chi_x,chi_h=cp.chi_h),cp
    next_h=min(cfg.h0,cfg.h_max)
    attempts=0
    rejects=0
    pending_x,pending_h=cp.chi_x,cp.chi_h
    for tick in times[times>0]:
        target=float(tick)
        while cp.time<target:
            prepare=bool(cfg.seed_time and cp.time==0 and target==cfg.seed_time)
            remaining=target-cp.time
            width=remaining if prepare else min(next_h,remaining)
            # Decimal observation grids may differ from h by one ulp at large t.
            # Land on the requested observation without taking a spurious residual step.
            if remaining-width <= 8*np.finfo(float).eps*max(1.,abs(cp.time),abs(target)):
                width=remaining
            tol=cfg.atol+cfg.rtol*norm(matrix(cp.x))
            bond_changed=(pending_x,pending_h)!=(cp.chi_x,cp.chi_h)
            base=replace(cp,chi_x=pending_x,chi_h=pending_h)
            paths=[]
            record=dict(kind="rejected",time=cp.time,start=cp.time,width=width,
                        trial_end=cp.time+width,target=target,requested_final=float(times[-1]),
                        attempt=attempts+1,chi_x=pending_x,chi_h=pending_h,bond_changed=bond_changed,
                        local_tolerance=tol,observation=False,paths=paths,reasons=[],preparation=prepare)
            reasons=record["reasons"]
            raw_before=None
            estimates=0.
            attempts+=1
            try:
                full,p,raw_before=_interval(model,base,width,cfg,structure,tol,prepare,stage_force=stage_force)
                paths.append(p)
                reasons.extend(p["reasons"])
                selected=full
                if cfg.adaptive and not reasons and not prepare:
                    fine=base
                    for _ in range(2):
                        fine,q,raw_before=_interval(model,fine,width/2,cfg,structure,tol,stage_force=stage_force)
                        paths.append(q)
                        reasons.extend(q["reasons"])
                        if reasons:
                            break
                    if not reasons:
                        comparison=_comparison(full,fine,paths,structure,bond_changed)
                        record["comparison"]=comparison
                        estimates=comparison["estimate"]
                        if estimates>tol:
                            reasons.append("step_discrepancy")
                        selected=fine
            except (ArithmeticError,np.linalg.LinAlgError) as exc:
                reasons.append("numerical_failure")
                record["error"]=str(exc)
            trunc=max((p["root_truncation"] for p in paths),default=0.)
            enlarge_x=(cfg.chi_max and pending_x<cfg.chi_max and
                       (trunc>(cfg.bond_tolerance or 8*tol) or "unresolved_storage_support" in reasons
                        or "unresolved_opening_support" in reasons or "negative_opening_after_storage" in reasons))
            enlarge_h=(cfg.chi_h_max and pending_h<cfg.chi_h_max and
                       ("witness_guard" in reasons or "unresolved_opening_factor_support" in reasons))
            if enlarge_x:
                reasons.append("root_bond_budget")
            if not reasons:
                end=target if width>=target-cp.time else cp.time+width
                cp=replace(selected,time=end,accepted=cp.accepted+1,local_error_sum=cp.local_error_sum+estimates)
                record.update(kind="accepted",time=end,observation=end==target,local_error_sum=cp.local_error_sum)
                if raw_before is not None:
                    record["_raw_before_repair"]=raw_before
                rejects=0
                if prepare:
                    next_h=min(cfg.h0,cfg.h_max)
                elif cfg.adaptive:
                    factor=.9*(tol/max(estimates,1e-30))**(1/3)
                    next_h=min(cfg.h_max,max(cfg.h_min,width*np.clip(factor,.35,2.)))
                else:
                    next_h=min(cfg.h0,cfg.h_max)
                yield record,cp
            else:
                rejects+=1
                if enlarge_x:
                    pending_x=min(2*pending_x,cfg.chi_max)
                    record["retry_chi_x"]=pending_x
                if enlarge_h:
                    pending_h=min(2*pending_h,cfg.chi_h_max)
                    record["retry_chi_h"]=pending_h
                if enlarge_x or enlarge_h:
                    next_h=width
                else:
                    next_h=width*.5 if estimates<=tol else width*float(np.clip(.8*(tol/estimates)**(1/3),.2,.7))
                yield record,cp
                if (rejects>=cfg.max_rejects or
                    (not (enlarge_x or enlarge_h) and (prepare or not cfg.adaptive or width<=cfg.h_min))):
                    yield dict(kind="failed",time=cp.time,requested_final=float(times[-1]),observation=False,
                               attempts=attempts,status="budget_exhausted",reasons=list(reasons)),cp
                    return
                next_h=max(cfg.h_min,next_h)
            if attempts>=cfg.max_attempts and cp.time<times[-1]:
                yield dict(kind="failed",time=cp.time,requested_final=float(times[-1]),observation=False,
                           attempts=attempts,status="budget_exhausted",reasons=["max_attempts"]),cp
                return
