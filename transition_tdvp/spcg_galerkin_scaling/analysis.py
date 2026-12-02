"""Summarize signed endpoint/path errors including failed attempts and refinement checks."""
import csv
import gzip
import json
from collections import Counter
from functools import lru_cache
from ..exact_solver_comparison.diagnostics import Scorer
from .general import Case,LOG,OUT,load_case


@lru_cache(maxsize=8)
def reference_scorer(model,cap):
    return Scorer(Case(model,4,cap,"E-A").model_instance(),cap)


def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    open_file=gzip.open if path.suffix==".gz" else open
    with open_file(path,"wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize():
    endpoints=[];observations=[];study=[]
    for path in sorted(LOG.glob("*.gz")):
        rows=load_case(path)
        spec=rows[0]["spec"]
        states=[r for r in rows if "metrics" in r]
        if not states:raise ValueError(f"No initial checkpoint in {path}")
        obs=[r for r in states if r["observation"]]
        events=[p for r in rows for p in r.get("paths",[])]
        stages=[s for p in events for s in p["stages"]]
        solves=[a for s in stages for a in s["force"]["solves"]]
        counts=Counter(r["kind"] for r in rows)
        last=states[-1]
        complete=abs(last["time"]-spec["stop"])<1e-13 and rows[-2]["kind"]=="accepted"
        fail=rows[-2]
        metrics=last["metrics"]
        data=dict(id=path.name,**spec,completed=complete,attained=last["time"],status=fail["kind"],
                  reason=",".join(fail.get("reasons",[])) or fail.get("message",""),
                  accepted=counts["accepted"],rejected=counts["rejected"],attempted_stages=len(stages),
                  attempted_solves=len(solves),attempted_iterations=sum(a.get("iterations",0) or 0 for a in solves),
                  rejected_repairs=sum(p["repair"] for r in rows if r["kind"]=="rejected" for p in r["paths"]),
                  accepted_path_repairs=sum(p["repair"] for r in states for p in r.get("paths",[])[-2:]),
                  trial_openings=sum(p["opening"] for p in events),tightenings=sum(s["force"]["tightened"] for s in stages),
                  max_realized_root=max(r["actual_root_bond"] for r in states),max_realized_factor=max(r["actual_witness_bond"] for r in states),
                  largest_step_discrepancy=max((r["comparison"]["estimate"] for r in rows if "comparison" in r),default=None),
                  largest_attempted_truncation=max((p["root_truncation"] for p in events),default=0.),
                  largest_attempted_displacement=max((s["force"]["displacement"] for s in stages),default=0.),
                  max_trace_drift=max(abs(r["metrics"]["trace_drift"]) for r in states),
                  peak_accepted_negative=max(r["metrics"]["negative_norm"] for r in states),
                  sign_identity_defect=max(abs(r["metrics"]["sign_identity_residual"]) for r in states),
                  seconds=rows[-1]["elapsed_seconds"],attained_cp=metrics["cp_error"],
                  endpoint_cp=metrics["cp_error"] if complete else None,
                  peak_observed_to_attained=max(r["metrics"]["cp_error"] for r in obs),
                  peak_internal_to_attained=max(r["metrics"]["cp_error"] for r in states),
                  endpoint_floor=metrics["chi_error_floor"] if complete else None,
                  endpoint_ttsvd=metrics["normalized_tt_svd_error"] if complete else None)
        endpoints.append(data)
        bytime={}
        for r in obs:
            m=r["metrics"]
            o=dict(id=path.name,model=spec["model"],n=spec["n"],arm=spec["arm"],chi=spec["chi"],alpha=spec["alpha"],time=r["time"],
                   actual_root=r["actual_root_bond"],actual_factor=r["actual_witness_bond"],**{k:v for k,v in m.items() if not isinstance(v,dict)})
            observations.append(o)
            bytime[r["time"]]=o
        study.append((spec,bytime,complete))
    write_csv(OUT/"general_endpoints.csv",endpoints)
    write_csv(OUT/"general_observations.csv.gz",observations)
    thresholds=[]
    for model in ("fermion","s120"):
        for arm in ("S-PCG","S-II-P"):
            for t in (.016,.04,.1,.25,.5,1.,2.):
                for eps in (.01,.001,.0001,.00001):
                    for mode in ("end","path"):
                        qualifies=[];adequate=[];floor_hits=[];tt_hits=[];details={}
                        for cap in (2,4,8,16):
                            matched=[(s,o) for s,o,_ in study if s["model"]==model and s["n"]==4 and s["arm"]==arm and s["chi"]==cap
                                     and s["mesh"]=="adaptive" and not(s["growth"] or s["factor"] or s["dark"]) and s["seed"]==.001 and
                                     s["witness"]=="davidson" and t in o]
                            def select(tol,linear):
                                ok=[(s,o) for s,o in matched if s["linear"]==linear and s["tol"]==tol]
                                return min(ok,key=lambda e:e[0]["stop"])[1] if ok else None
                            coarse=fine=tight=None
                            fine_tol=1e-5
                            for t1,t2 in ((2e-6,1e-6),(2e-5,1e-5),(1e-4,1e-5)):
                                triple=select(t1,1e-7),select(t2,1e-7),select(t2,1e-9)
                                if all(triple):
                                    coarse,fine,tight=triple
                                    fine_tol=t2
                                    break
                            reference=reference_scorer(model,cap)
                            keys=Case(model,4,cap,arm,stop=t).times() if mode=="path" else [t]
                            if max(reference.representation(k)["chi_error_floor"] for k in keys)<=eps:floor_hits.append(cap)
                            if max(reference.representation(k)["normalized_tt_svd_error"] for k in keys)<=eps:tt_hits.append(cap)
                            if not all((coarse,fine,tight)):
                                details[cap]="missing_completed_prefix";continue
                            keys=[k for k in coarse if k<=t] if mode=="path" else [t]
                            if any(k not in fine or k not in tight for k in keys):raise ValueError("unequal observations")
                            time_change=max(abs(coarse[k]["cp_error"]-fine[k]["cp_error"]) for k in keys)
                            force_change=max(abs(tight[k]["cp_error"]-fine[k]["cp_error"]) for k in keys)
                            value=max(tight[k]["cp_error"] for k in keys)
                            validation_scores=[max(traj[k]["cp_error"] for k in keys) for traj in (coarse,fine,tight)]
                            seed_runs=[o for s,o,_ in study if s["n"]==4 and s["chi"]==cap and s["model"]==model and s["arm"]==arm and s["mesh"]=="adaptive" and s["tol"]==fine_tol and s["linear"]==1e-7 and s["seed"]==.0005 and not(s["growth"] or s["factor"] or s["dark"]) and s["witness"]=="davidson" and t in o]
                            seed_change=None
                            if seed_runs:
                                # The two preparations have different first observation times.
                                shared=[k for k in keys if k in seed_runs[0]]
                                seed_change=max((abs(fine[k]["cp_error"]-seed_runs[0][k]["cp_error"]) for k in shared),default=0.)
                                validation_scores.append(max(seed_runs[0][k]["cp_error"] for k in seed_runs[0] if k<=t) if mode=="path" else seed_runs[0][t]["cp_error"])
                            margin=max(time_change,force_change,seed_change or 0.)
                            adequate_case=margin<=eps/5
                            details[cap]=dict(local_pair=[t1,t2],error=value,time_change=time_change,force_change=force_change,seed_change=seed_change,validation_scores=validation_scores,validated=adequate_case)
                            if adequate_case:adequate.append(cap)
                            if adequate_case and max(validation_scores)<=eps and (seed_change is not None or value<.8*eps):qualifies.append(cap)
                        thresholds.append(dict(model=model,arm=arm,n=4,epsilon=eps,scope=mode,T=t,
                            minimum_validated_tested_cap=min(qualifies,default=None),time_force_checked_caps=json.dumps(adequate),
                            necessary_tested_cap=min(floor_hits,default=None),achievable_tested_cap=min(tt_hits,default=None),
                            details=json.dumps(details,separators=(",",":"))))
    write_csv(OUT/"coherent_thresholds.csv",thresholds)


if __name__=="__main__":summarize()
