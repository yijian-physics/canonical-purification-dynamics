"""Transactional validation controller with a quadrature-free root-only budget."""
from dataclasses import dataclass,replace
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import matrix
from ..adaptive_stabilized import controller as c
from ..spcg_galerkin_scaling.stage import stage_provider
from .policies import Retraction,finish_policy,invariant_probe


@dataclass(frozen=True)
class Policy:
    witness:str="full"
    retraction:str="polar"
    rank:str="probe"
    time_policy:str="fixed"
    target:float=0.
    cap_max:int=0
    factor_max:int=0
    method:str="hermite"
    max_attempts:int=400
    min_h:float=1e-8


def initial_state(model,cfg,structure,witness):
    x=structure.store(c.psd_root(model.initial_density),cfg.chi_x,True)
    h=None if witness=="none" else structure.store(c.psd_root(c.psd_root(model.initial_density)),cfg.chi_h)
    return c.Checkpoint(0.,x,h,cfg.chi_x,cfg.chi_h)


def dense_cost(model,left,right,h,method="hermite",subdivide=0):
    from .certificate import dense_interval
    return dense_interval(matrix(left.x),matrix(right.x),h,model.rhs,methods=(method,),
                          subdivide=subdivide,product=False)


def initial_unsigned_bound(x,physical,density_error):
    from .local_telescope import root
    seed_root=c.psd_root(physical)
    seed_residual=c.trace_norm(seed_root@seed_root-physical)
    return min(float(np.sqrt(density_error)),
               float(np.linalg.norm(root(x,np.abs)-seed_root)+np.sqrt(seed_residual)))


def signed_receipt(cp,density):
    from .certificate import CertificateState
    x=c.herm(matrix(cp.x))
    eig=np.linalg.eigvalsh(x)
    negative=c.norm(np.minimum(eig,0.))
    lower=float(eig[0])
    true_lower=float(np.sqrt(max(0.,max(0.,lower)**2-density)))
    return CertificateState(time=0.,density=0.).propose(cp.time,density,negative=negative,root_lower=lower,
                    true_root_lower=true_lower,rank=len(x),root_norm_upper=float(np.linalg.norm(x)))


def information(paths):
    stages=[s for p in paths for s in p["stages"]]
    solves=[k for s in stages for k in s["force"]["solves"]]
    return dict(stages=len(stages),solves=len(solves),iterations=sum(k.get("iterations",0) or 0 for k in solves),
                peak_solve_bond=max((k.get("peak_measured_bond",0) for k in solves),default=0),
                max_full_residual=max((k.get("full_residual_abs",0.) for k in solves),default=0.),
                max_projected_residual=max((k.get("projected_residual_abs",0.) for k in solves),default=0.),
                max_used_force=max((s["force"]["used_norm"] for s in stages),default=0.),
                smallest_retained=min((s["force"]["range"]["smallest_retained"] for s in stages
                    if s["force"]["range"]["smallest_retained"] is not None),default=None),
                tightened=sum(s["force"]["tightened"] for s in stages),
                attempted_openings=sum(p["opening"] for p in paths),attempted_repairs=sum(p["repair"] for p in paths),
                witness_fits=sum(p["witness"].get("fits",1) for p in paths if "witness" in p),
                witness_iterations=sum(p.get("witness",{}).get("iterations",0) for p in paths),
                probe_calls=sum(z.get("reason") not in ("verified_full_support","verified_full_odd_support")
                                for p in paths for z in p["opening_checks"]),
                skipped_probes=sum(z.get("reason") in ("verified_full_support","verified_full_odd_support")
                                for p in paths for z in p["opening_checks"]),
                truncation=max((p["root_truncation"] for p in paths),default=0.))


def evolve(model,times,cfg,arm,policy):
    """Yield (audit, last committed checkpoint, newly accepted segment endpoints).

    A strict rejection yields the identical incoming checkpoint and accumulated
    density certificate. Trial factor fits, adaptive half-steps and caps remain
    provisional. Only the retry width/cap/budgets can change after rejection.
    """
    times=np.asarray(times,float)
    if (len(times)<2 or times[0]!=0 or np.any(np.diff(times)<=0) or not np.isfinite(times).all()
        or policy.target<0 or policy.time_policy not in ("fixed","doubling","embedded","defect")):
        raise ValueError("invalid times or policy")
    struct=Retraction(model.n,cfg.support,lazy=policy.retraction=="lazy_abs")
    cfg=replace(cfg,retraction="polar" if policy.retraction=="lazy_abs" else policy.retraction)
    cp=initial_state(model,cfg,struct,policy.witness)
    x=matrix(cp.x)
    density=c.trace_norm(x@x-model.initial_density)
    from . import local_telescope as telescope
    amplitude=initial_unsigned_bound(x,model.initial_density,density)
    yield dict(kind="initial",t=0.,observation=True,committed_density=density),cp,()
    next_h=cfg.h0
    total=consecutive=0
    pending_x,pending_h=cp.chi_x,cp.chi_h
    base_force=stage_provider(arm)
    finalizer=finish_policy(policy.witness)
    strict=policy.target>0
    for target in times[1:]:
        while cp.time<target:
            total+=1
            remain=target-cp.time
            width=min(next_h,remain)
            if remain-width<=2e-15*max(1.,target):width=remain
            prep=cp.time==0 and cfg.seed_time>0
            base=replace(cp,chi_x=pending_x,chi_h=pending_h)
            paths=[];nodes=[];reasons=[]
            estimate=0.;candidate_cert=None;cp_increment=0.;cert_time=0.;integral=0.;costs=[]
            numer=perf_counter()
            def interval(st,dh,prepare=False):
                first=[]
                def force(*args):
                    k,a=base_force(*args)
                    if policy.time_policy=="embedded" and not first:first.append(k)
                    return k,a
                out,p,_=c._interval(model,st,dh,cfg,struct,cfg.atol,prepare,stage_force=force,finish=finalizer,
                                   rank_probe=invariant_probe if policy.rank=="invariant" else c.opening_probe)
                paths.append(p);reasons.extend(p["reasons"])
                if policy.time_policy=="embedded" and first and not reasons:
                    pred,_=struct.retract(matrix(st.x)+dh*first[0],st.chi_x,cfg.retraction)
                    p["embedded_difference"]=c.norm(matrix(pred)-matrix(out.x))
                return out
            try:
                full=interval(base,width,prepare=prep)
                nodes=[full]
                if not reasons and not prep and policy.time_policy=="doubling":
                    middle=interval(base,width/2)
                    if not reasons:
                        end=interval(middle,width/2)
                        nodes=[middle,end]
                        if not reasons:
                            nonsmooth=any(p["opening"] or p["repair"] or p["root_truncation"]>1e-10 or
                                any(s["retraction"]["branch_move"]>1e-10 for s in p["stages"]) for p in paths)
                            estimate=c.norm(matrix(full.x)-matrix(end.x))/(1 if nonsmooth else 3)
                elif policy.time_policy=="embedded" and not prep:
                    estimate=paths[-1].get("embedded_difference",0.)
                if estimate>cfg.atol:reasons.append("local_discrepancy")
                if (not reasons and policy.factor_max>pending_h and paths[-1].get("witness_distance") is not None and
                    paths[-1]["witness_distance"]>max(.001,10*cfg.atol)):
                    reasons.append("factor_storage_budget")
                if not reasons and strict:
                    started=perf_counter()
                    def evaluate(sub):
                        side=base;increment=0.;local_cp=0.;audits=[];passes=True
                        for node in nodes:
                            if policy.method=="local_channel":
                                a,b=matrix(side.x),matrix(node.x)
                                local=telescope.interval(a,b,node.time-side.time,model.rhs)
                                increment+=local["density"];local_cp+=local["absolute_cp"]
                                result=min(signed_receipt(node,density+increment).cp_bound,
                                           amplitude+local_cp+2*c.negativity(b))
                                audits.append(local["density"])
                                passes=passes and result<=policy.target*np.sqrt(min(1.,node.time/times[-1]))
                                side=node
                                continue
                            v=dense_cost(model,side,node,node.time-side.time,policy.method,sub)
                            increment+=v["density_bound"];audits.append(v["density_bound"])
                            receipt=signed_receipt(node,density+increment)
                            result=receipt.cp_bound
                            passes=passes and receipt.cp_bound is not None and receipt.cp_bound<=policy.target*np.sqrt(min(1.,node.time/times[-1]))
                            side=node
                        return increment,result,passes,audits,local_cp
                    integral,candidate_cert,ok,costs,cp_increment=evaluate(0)
                    if not ok and policy.method!="local_channel":integral,candidate_cert,ok,costs,cp_increment=evaluate(2)
                    if not ok:reasons.append("global_defect_budget")
                    cert_time=perf_counter()-started
            except (ArithmeticError,np.linalg.LinAlgError) as exc:
                reasons.append(type(exc).__name__+": "+str(exc))
            stats=information(paths)
            elapsed=perf_counter()-numer-cert_time
            record=dict(t=cp.time,h=width,attempt=total,target=float(target),observation=False,reasons=reasons,
                local_estimate=estimate,trial_cp_bound=candidate_cert,trial_density_increment=integral if strict and costs else None,
                committed_unsigned_path=amplitude if strict and policy.method=="local_channel" else None,subinterval_bounds=costs,numerical_seconds=elapsed,certificate_seconds=cert_time,chi_x=pending_x,
                chi_h=pending_h,**stats)
            if not reasons:
                cp=replace(nodes[-1],time=target if width==remain else cp.time+width,accepted=cp.accepted+1)
                density+=integral
                amplitude+=cp_increment
                record.update(kind="accepted",committed_unsigned_path=amplitude if strict and policy.method=="local_channel" else None,t=cp.time,observation=cp.time==target,committed_density=density if strict else None,
                              accepted_openings=sum(p["opening"] for p in (paths[-2:] if len(nodes)==2 else paths[-1:])))
                consecutive=0
                if prep:next_h=cfg.h0
                elif policy.time_policy in ("doubling","embedded"):
                    exponent=1/(3 if policy.time_policy=="doubling" else 2)
                    next_h=min(cfg.h_max,max(policy.min_h,width*np.clip(.9*(cfg.atol/max(estimate,1e-30))**exponent,.4,2.)))
                elif policy.time_policy=="defect":next_h=min(cfg.h_max,1.5*width)
                else:next_h=min(cfg.h_max,cfg.h0)
                yield record,cp,tuple(nodes)
            else:
                consecutive+=1
                record.update(kind="rejected",committed_density=density if strict else None)
                yield record,cp,()
                grow=policy.cap_max and (pending_x<policy.cap_max or pending_h<policy.cap_max) and (
                    stats["truncation"]>cfg.atol or any("support" in s or "opening" in s or "witness" in s for s in reasons))
                if "factor_storage_budget" in reasons and pending_h<policy.factor_max:
                    pending_h=min(policy.factor_max,2*pending_h)
                    grow=True
                    next_h=width
                elif grow:
                    pending_x=min(policy.cap_max,2*pending_x);pending_h=min(policy.cap_max,2*pending_h)
                    next_h=width
                else:next_h=width/2
                if (consecutive>=12 or (not grow and (width<=policy.min_h or (not strict and policy.time_policy=="fixed")))):
                    yield dict(kind="failed",t=cp.time,reasons=reasons,committed_density=density if strict else None),cp,()
                    return
            if total>=policy.max_attempts and cp.time<times[-1]:
                yield dict(kind="failed",t=cp.time,reasons=["attempt_budget"],committed_density=density if strict else None),cp,()
                return
