"""Tabulate actual and certified accuracy separately; classify time refinements and censoring."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from subprocess import check_output
import csv, gzip, hashlib, json, os, platform, sys
import numpy as np
import scipy
from .ring_native import OUT,Case,load
from ..spcg_galerkin_scaling.ring_reference import split_refs

R=OUT.parent
TARGETS=(.01,.001,.0001)


def read(p):
    if not p.exists():return []
    with gzip.open(p,"rt") as f:return [json.loads(l) for l in f]


def table(name,rows):
    if not rows:return
    with (R/name).open("w") as f:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


@lru_cache(None)
def refs(n,a,prep):
    return {round(r["t"],8):r for r in read(split_refs(n,a,prep))}


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024**2),b""):h.update(block)
    return h.hexdigest()


def collect():
    cases=[];observations=[];mani=[];tight=[];stage=[]
    base=check_output(["git","rev-parse","HEAD"],text=True).strip()
    version=dict(source_parent=base,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
            machine=platform.machine(),system=platform.system(),source_sha256={p.name:digest(p) for p in sorted(R.parent.glob("ring_*.py"))},threads={k:os.environ.get(k) for k in
            ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS")})
    for folder in sorted(OUT.iterdir()):
        if not (folder/"run.jsonl.gz").exists():continue
        run=load(folder);c=Case(**run[0]["case"]);stop=run[-2]
        if stop["kind"] not in ("completed","failed"):raise ValueError(folder)
        score=read(folder/"score.jsonl.gz");cert=read(folder/"certificate.jsonl.gz")
        ref=refs(c.n,c.alpha,c.prep)
        ss={round(r["t"],8):r for r in score if "t" in r}
        cc={round(r["t"],8):r for r in cert if "t" in r}
        accepted=[r for r in run if "checkpoint" in r]
        attempts=[r for r in run if r["kind"]=="attempt"]
        stages=[s for r in attempts for s in r["stages"]]
        resumed=next((i+1 for i,r in enumerate(run) if r["kind"]=="resumed"),0)
        new_force_evaluations=sum(len(r["stages"]) for r in run[resumed:] if r["kind"]=="attempt")
        key=dict(name=folder.name,n=c.n,alpha=c.alpha,arm=c.arm,chi=c.chi,prep=c.prep,
                 metric=c.metric,warm=c.warm,guard=c.guard,adaptive=c.adaptive,mesh=c.mesh,h=c.h,
                 T=c.T,work=c.work,max_work=c.max_work,rtol=c.rtol)
        series=[];all_cp=[]
        for row in accepted:
            t=round(row["t"],8);score_row=ss.get(t,{});bounds=cc.get(t,{})
            if score_row.get("cp") is not None:all_cp.append(score_row["cp"])
            if t in ss and t in cc and "cp" in score_row:
                tight.append(dict(name=folder.name,t=t,actual=score_row["cp"],cp_upper=bounds["cp"],
                             density_actual=score_row["density_l1"],density_upper=bounds["density"]))
            if not row.get("observation"):continue
            q=ref.get(t,{})
            rec=dict(**key,t=t,cp=score_row.get("cp"),cp_observer_lower=score_row.get("cp_lower"),
                     cp_observer_upper=score_row.get("cp_upper"),density_l1=score_row.get("density_l1"),
                     cp_cert=bounds.get("cp",row.get("cp_upper")),density_cert=bounds.get("density",row.get("density_bound")),
                     negative=score_row.get("negative"),even=score_row.get("sector_leak"),floor=score_row.get("floor"),
                     odd_ttsvd=score_row.get("odd_ttsvd"),ref_stationary_l1=q.get("stationary_l1"),bond=row["root_bond"])
            series.append(rec);observations.append(rec)
        latest=ss.get(round(stop["t"],8),{});upper=cc.get(round(stop["t"],8),{}).get("cp",stop.get("cp_upper"))
        p=[r["cp"] for r in series if r.get("cp") is not None]
        rec=dict(**key,status=stop["kind"],attained=stop["t"],reason=stop.get("reason"),
            achieved_endpoint=latest.get("cp"),target_endpoint_cp=latest.get("cp") if stop["kind"]=="completed" else None,peak_observations=max(p,default=None),peak_every_stored=max(all_cp,default=None),
            initial_cp=ss.get(0.,{}).get("cp"),final_cp_certificate=upper,
            reference_lower=latest.get("cp_lower"),reference_upper=latest.get("cp_upper"),
            achieved_max_bond=max(r["root_bond"] for r in accepted),factor_bond=0,
            peak_work_bond=max((s["work_bond"] for s in stages),default=0),
            stage_evaluations=len(stages),new_force_evaluations=new_force_evaluations,iterations=sum(s["iterations"] for s in stages),
            retries=sum(s.get("work_retry",False) for s in stages),accepted_steps=sum(r["accepted"] for r in attempts),
            rejected_steps=sum(not r["accepted"] for r in attempts),
            numerical_seconds=run[-1]["seconds"],worker_peak_rss_mib=run[-1]["rss_mib"],
            observer_seconds=score[-1].get("resource_seconds") if score else None,
            certificate_replay_seconds=cert[-1].get("resource_seconds") if cert else None,
            force_seconds=sum(s["seconds"] for s in stages),setup_seconds=sum(s["setup_seconds"] for s in stages),
            max_forward=max((s["forward_bound"] for s in stages),default=None),
            max_discard=max((s.get("discarded",0) for s in stages),default=0),
            min_attempt_lower=min((s["lower"] for s in stages),default=None))
        cases.append(rec)
        if c.n in (6,8) and c.T==.5 and c.prep=="uniform":
            stage.append(dict(**rec,median_iterations=np.median([s["iterations"] for s in stages]) if stages else None))
        mani.append(dict(**version,**rec,seed=run[0]["seed"],case=run[0]["case"],
            hashes={x.name:digest(x) for x in sorted(folder.glob("*")) if x.suffix in (".gz",".npz")}))
    with (R/"ring_manifest.jsonl").open("w") as f:
        for r in mani:f.write(json.dumps(r,allow_nan=False)+"\n")
    table("ring_cases.csv",cases);table("ring_observations.csv",observations);table("ring_certificate_checks.csv",tight)
    table("ring_ablation.csv",stage);return cases,observations


def thresholds(obs):
    grouped=defaultdict(dict);per_case=defaultdict(list)
    for r in obs:
        if r["metric"]=="product" and not r["warm"] and r["guard"]=="residual" and r["adaptive"]=="fixed" and r["mesh"]=="new" and r["prep"]=="uniform":
            per_case[r["name"]].append(r)
    for name,series in per_case.items():
        peak=0.;mb=0.
        for r in series:
            if r["cp"] is None:continue
            peak=max(peak,r["cp"])
            if r["cp_cert"] is not None:mb=max(mb,r["cp_cert"])
            key=(r["n"],r["alpha"],r["arm"],r["t"])
            if r["t"]<=0:continue
            grouped[key].setdefault(r["chi"],[]).append((r["h"],r["rtol"],r["cp"],peak,r["cp_cert"],mb,name))
    rows=[]
    for (n,a,arm,t),bycap in sorted(grouped.items()):
        reference=refs(n,a,"uniform")
        for ix,measure in ((2,"endpoint"),(3,"peak_common")):
            relevant=[r for tt,r in reference.items() if (tt==t if measure=="endpoint" else tt<=t)]
            for eps in TARGETS:
                if not relevant:lower=None
                else:
                    lower=max(next((k for k in range(1,len(z["s"])+1) if np.linalg.norm(z["s"][k:])<=eps),len(z["s"]))
                              for ref in relevant for z in ref["schmidt"])
                coarse=[];stable=[];cert=[];tested=[];unpaired=[];sources=[]
                for cap,trials in sorted(bycap.items()):
                    tested.append(cap)
                    observed=[q for q in trials if q[ix]<=eps]
                    if observed:coarse.append(cap)
                    for u in observed:
                        # For the finest pair the change must fit one fifth of the requested
                        # target. Both values must independently pass. Smaller h may use the
                        # same force tolerance or tighten it, and both force gates passed.
                        for v in observed:
                            if u[0]<v[0] and u[1]<=v[1] and abs(u[ix]-v[ix])<=eps/5:
                                stable.append(cap);sources.extend([u[-1],v[-1]]);break
                        if cap in stable:break
                    if not any(u[0]!=v[0] for u in trials for v in trials):unpaired.append(cap)
                    if any(q[4] is not None and q[4 if ix==2 else 5]<=eps for q in trials):cert.append(cap)
                mn=min(stable,default=None)
                rows.append(dict(n=n,alpha=a,arm=arm,t=t,metric=measure,epsilon=eps,tested=" ".join(map(str,tested)),
                    smallest_observed=min(coarse,default=None),smallest_time_refined=mn,smallest_certified=min(cert,default=None),
                    necessary_cut_rank=lower,refined_over_necessary=mn/lower if mn and lower else None,
                    no_second_h=" ".join(map(str,unpaired)),refinement_sources=" ".join(sorted(set(sources)))))
    table("ring_thresholds.csv",rows)


def certified_caps(obs):
    series=defaultdict(list);points=defaultdict(list)
    for r in obs:
        if r["prep"]=="uniform":series[r["name"]].append(r)
    for name,rows in series.items():
        peak=0.
        for r in rows:
            if r["cp_cert"] is None:continue
            peak=max(peak,r["cp_cert"])
            if r["t"]>0:points[(r["n"],r["alpha"],r["arm"],r["t"])].append((r["chi"],r["cp_cert"],peak,name))
    out=[]
    for (n,a,arm,t),vals in sorted(points.items()):
        for eps in TARGETS:
            for i,label in ((1,"endpoint"),(2,"peak_common")):
                ranked=[r for r in vals if r[i]<=eps]
                cap=min((r[0] for r in ranked),default=None)
                out.append(dict(n=n,alpha=a,arm=arm,t=t,epsilon=eps,metric=label,smallest_certified=cap,
                    tested=" ".join(map(str,sorted(set(r[0] for r in vals)))),
                    successful_paths=" ".join(r[-1] for r in ranked if r[0]==cap)))
    table("ring_certified_caps.csv",out)


def equivalence(cases,obs):
    population=defaultdict(list)
    for r in obs:population[r["name"]].append(r)
    chosen=[r for r in cases if r["prep"]=="uniform" and r["n"] in (6,8) and
            r["alpha"] in (.44,.46) and r["chi"]==4 and r["T"]==.5 and r["h"]==.1]
    keys=lambda r:(r["n"],r["alpha"],r["arm"])
    baseline={keys(r):r for r in chosen if r["adaptive"]=="fixed" and r["metric"]=="product"
              and r["guard"]=="residual" and not r["warm"]}
    rec=[]
    for r in chosen:
        base=baseline[keys(r)]
        for eps in TARGETS:
            for sensitivity in (.05,.1,.2):
                vals=(r["achieved_endpoint"],r["peak_observations"],base["achieved_endpoint"],base["peak_observations"])
                ok=r["status"]==base["status"]=="completed" and all(x is not None for x in vals)
                if ok:
                    e,p,eb,pb=vals
                    classification=(e<=eps)==(eb<=eps) and (p<=eps)==(pb<=eps)
                    ed=e-eb;pd=p-pb
                    support=all(q["negative"] is not None and q["negative"]<=1e-7 and q["even"] is not None and q["even"]<=1e-7
                                for q in population[r["name"]])
                    valid=classification and support and ed<=max(1e-10,sensitivity*max(eb,eps)) and pd<=max(1e-10,sensitivity*max(pb,eps))
                else:classification=False;support=False;valid=False;ed=pd=None
                rec.append(dict(n=r["n"],alpha=r["alpha"],arm=r["arm"],name=r["name"],baseline=base["name"],
                    epsilon=eps,sensitivity=sensitivity,family="fixed force" if r["adaptive"]=="fixed" else "integrator",
                    endpoint=r["achieved_endpoint"],peak=r["peak_observations"],endpoint_excess=ed,peak_excess=pd,
                    same_classification=classification,clean_sampled_support=support,pass_at_this_resolution=valid,
                    strict_certified_target=(r["final_cp_certificate"] is not None and r["final_cp_certificate"]<=eps),
                    independent_variant_refinement="baseline repeats only; equivalence provisional"))
    table("ring_equivalence.csv",rec)


if __name__=="__main__":
    cases,obs=collect();thresholds(obs);certified_caps(obs);equivalence(cases,obs)
