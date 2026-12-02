"""Matched finite-chain force provider. The TN-only path lives in tensor_evolution."""
import numpy as np
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from ..adaptive_stabilized import controller as c
from ..davidson import davidson_force, herm
from ..method_a import preconditioned_force
from ..exact_solver_comparison.solvers import exact_ambient_force
from .charge_frame import make_space
from .full_frame import solve_if_complete
from .projected_solver import projected_force


def stage_provider(arm):
    projected=arm in ("S-II","S-II-P","E-II","II-J","II-identity","S-II-P-full")
    methods={"S-II":"lsmr","S-II-P":"product","E-II":"exact","II-J":"jacobi","II-identity":"identity","S-II-P-full":"product"}
    def stage_force(model,stage,h,cfg,structure,tol):
        if not projected and structure.kind!="odd":
            return c.force(model,stage,h,cfg,structure,tol)
        a=herm(matrix(stage))
        raw=herm(model.rhs(a@a))
        rhs=structure.project(raw)
        audit=c._range_audit(a,rhs,cfg.cutoff)
        support="odd" if structure.kind=="odd" else "none"
        block=a[np.ix_(c.odd_mask(model.n),c.odd_mask(model.n))] if support=="odd" else a
        low=float(np.linalg.eigvalsh(block)[0])
        lower=low if low>2e-12 else None
        source=matrix_to_mpo(rhs,model.n)
        def one(rtol,budget):
            if projected:
                candidate=(solve_if_complete(stage,rhs,rtol,budget,cfg.cutoff)
                           if arm=="S-II-P-full" and structure.kind=="none" else None)
                if candidate is None:
                    force,info=projected_force(stage,source,support=support,solver=methods[arm],
                        positive_lower_bound=lower,rtol=rtol,maxiter=budget,cutoff=cfg.cutoff,
                        dense_range=model.n<=4)
                    if arm=="S-II-P-full":info["complete_frame_control"]=False
                else:
                    force,info=candidate
                k=matrix(force)
                info=dict(info,backend=arm,rtol=rtol,budget=budget,force_norm=c.norm(k))
            else:
                if arm=="E-A":
                    f,info=exact_ambient_force(a,rhs,cutoff=cfg.cutoff)
                elif low < -1e-12:
                    f,info=davidson_force(a,rhs,rtol=rtol,maxiter=budget)
                else:
                    fm,info=preconditioned_force(stage,rhs,rtol=rtol,maxiter=budget)
                    f=matrix(fm)
                space=make_space(stage,support)
                k=matrix(space.project(matrix_to_mpo(structure.project(f),model.n)))
                res=herm(a@f+f@a-rhs)
                info=dict(c.compact(info),backend=arm,rtol=rtol,budget=budget,
                          force_norm=c.norm(f),full_residual_abs=c.norm(res),
                          projected_residual_abs=c.norm(matrix(space.project(matrix_to_mpo(res,model.n)))) if c.norm(res)>1e-13 else c.norm(res),
                          rhs_norm=c.norm(rhs))
            radial=float(np.vdot(a,k).real)
            k=structure.project(k-radial*a)
            info.update(used_norm=c.norm(k),radial_removed=radial,displacement=h*c.norm(k),
                        used_ambient_residual_abs=c.norm(a@k+k@a-rhs),used_forbidden=structure.forbidden(k))
            return k,info
        k,info=one(cfg.force_rtol,cfg.maxiter)
        solves=[info]
        size=info.get("projected_rhs_norm",c.norm(rhs)) if projected else c.norm(rhs)
        key="projected_residual_abs" if projected else "full_residual_abs"
        acceptable=max(2e-12,1.01*cfg.force_rtol*size)
        good=info[key]<=acceptable and info["status"]=="converged"
        gap=audit["smallest_retained"]
        flag=not good or h*c.norm(k)>.15 or (not projected and gap and h*info[key]/gap>.2*tol)
        if flag and arm not in ("E-A","E-II"):
            for i,budget in enumerate((min(4*cfg.maxiter,cfg.tight_maxiter),cfg.tight_maxiter)):
                trial,info=one(max(1e-13,cfg.force_rtol*10**(-2-i)),budget)
                delta=h*c.norm(trial-k)
                info.update(velocity_change=c.norm(trial-k),step_change=delta)
                solves.append(info)
                k=trial
                good=info[key]<=acceptable and delta<=max(1e-12,.2*tol)
                if good:break
        if not projected and audit["null_source"]>acceptable:good=False
        return k,dict(range=audit,source_support_defect=c.norm(raw-rhs),desired_backend=arm,
                      solves=solves,tightened=len(solves)>1,reliable=bool(good),used_norm=c.norm(k),
                      displacement=h*c.norm(k),status=info["status"])
    return stage_force
