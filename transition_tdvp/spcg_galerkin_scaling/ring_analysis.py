"""Compact reproducible tables for the exponential diagonal SWSSB tier."""
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
import os
import platform
import sys
import scipy
from pathlib import Path
import numpy as np
from .ring_reference import OUT,TARGETS,TIMES


def read(path):
    with gzip.open(path,"rt") as f:
        return [json.loads(line) for line in f]


def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    opener=gzip.open if path.suffix==".gz" else open
    tmp=path.with_name(path.name+f".{os.getpid()}.partial")
    with opener(tmp,"wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)
    os.replace(tmp,path)


def summarize():
    endpoints=[];samples=[];frozen=[];manifest=[]
    study=OUT.parent.parent
    files=[study/"ring_force.py",study/"ring_runs.py",study/"ring_reference.py",
           study.parent/"swssb.py",study.parent/"adaptive_stabilized"/"scan_tdvp.py"]
    source_hash={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    provenance=dict(base="48b9ca200883e5cb284f910e9c44ef4bbfbbdd54",python=sys.version.split()[0],
                    numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
                    threads_per_blas=1,source_sha256=source_hash)
    (OUT/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    for path in sorted((OUT/"runs").glob("*.jsonl.gz")):
        header,*rows=read(path)
        c=header["case"];name=header["name"]
        obs=[r for r in rows if r.get("observation")]
        scored=[r for r in rows if "score" in r]
        accepted=[r for r in rows if r.get("accepted")]
        failures=[r for r in rows if r["kind"]=="failed"]
        rejections=Counter(k for r in rows for k in r.get("reasons",[]))
        stages=[s for r in rows for p in r.get("paths",[]) for s in p["stages"]]
        attained=rows[-1].get("end",rows[-1]["t"])
        completed=not failures and attained==c["stop"]
        end=dict(**c,name=name,attained=attained,status="completed" if completed else "failed",
                 accepted=len(accepted),rejected=sum(r.get("accepted")==False for r in rows),
                 rejection_reasons=json.dumps(rejections,sort_keys=True),elapsed_s=header["elapsed_integration_s"],
                 error_last_scored=scored[-1]["score"]["cp"],endpoint_cp=obs[-1]["score"]["cp"] if completed else None,
                 peak_observations=max(r["score"]["cp"] for r in obs),peak_scored=max(r["score"]["cp"] for r in scored),
                 peak_accepted_steps=(max(r["score"]["cp"] for r in scored) if header["internal_scored"] else None),
                 peak_density_l1=max(r["score"]["density_l1"] for r in scored),
                 max_negative=max(r["score"]["negative"] for r in scored),
                 max_forbidden=max(r["score"]["odd_defect"] for r in scored),
                 max_sign_identity=max(abs(r["score"]["sign_identity_residual"]) for r in scored),
                 max_trace_drift=max(abs(r["score"]["trace_drift"]) for r in scored),
                 realized_chi=max([r["realized_chi"] for r in accepted] or [1]),
                 openings=sum(r.get("accepted",False) and any(p["opening"] for p in r["paths"]) for r in rows),
                 force_evaluations=len(stages),max_forward_bound=max([s["forward_bound"] for s in stages] or [0.]),
                 max_iterations=max([s["iterations"] for s in stages] or [0.]),total_iterations=sum(s["iterations"] for s in stages),
                 stopped_reason=failures[0]["reason"] if failures else "")
        endpoints.append(end)
        manifest.append(dict(name=name,**c,path=str(path.relative_to(OUT.parent.parent)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             status=end["status"],attained_t=attained,model="Zhang periodic SWSSB",representation="diagonal exponential vector",
                             support=header["support"],ref=header["ref"],witness=header["witness"],seed=None,realized_chi=end["realized_chi"],
                             held_out=header["held_out"],elapsed_s=end["elapsed_s"],provenance="results/ring/provenance.json",
                             command="python3 -c 'from transition_tdvp.spcg_galerkin_scaling.ring_runs import Case,run; run(Case(**"+
                             json.dumps(c,separators=(",",":"))+"),refresh=True)'"))
        for r in obs:
            t=r.get("end",r["t"])
            samples.append(dict(**c,name=name,t=t,**r["score"],realized=r.get("realized_chi"),status=end["status"]))
            if "frozen" in r:frozen.append(dict(**c,name=name,t=t,**r["frozen"]))
    write_csv(OUT/"endpoints.csv",endpoints);write_csv(OUT/"observations.csv.gz",samples)
    tmp=OUT/f"frozen.{os.getpid()}.partial"
    with gzip.open(tmp,"wt") as f:
        for r in frozen:f.write(json.dumps(r)+"\n")
    os.replace(tmp,OUT/"frozen.jsonl.gz")
    with (OUT/"manifest.jsonl").open("w") as f:
        for r in manifest:f.write(json.dumps(r)+"\n")
    return samples


def ref_tables():
    refs={};summary=[]
    for path in sorted((OUT/"references").glob("*.jsonl.gz")):
        for r in read(path):
            n,a,t,prep=r["n"],r["alpha"],r["t"],r["prep"]
            refs[(n,a,prep,t)]=r
            mid=r["schmidt"][n//2-1]
            summary.append(dict(n=n,alpha=a,t=t,prep=prep,S1_mid=mid["S1"],S2_mid=mid["S2"],
                                S1_max=max(d["S1"] for d in r["schmidt"]),S2_max=max(d["S2"] for d in r["schmidt"]),
                                interior_cmi_1=r["local"]["1"]["cmi"],interior_mi_1=r["local"]["1"]["mi"],
                                full_cmi_1=r["full_exterior_cmi"]["1"],distance_stationary_l1=r["stationary_l1"]))
    write_csv(OUT/"reference_summary.csv",summary)
    by_case=defaultdict(list)
    for (n,a,prep,t),r in refs.items():by_case[n,a,prep].append(r)
    ranks=[]
    for (n,a,prep),trajectory in sorted(by_case.items()):
        trajectory.sort(key=lambda r:r["t"])
        by_epsilon={eps:[] for eps in TARGETS}
        for j,r in enumerate(trajectory):
            prefix=trajectory[:j+1]
            for eps,needed in by_epsilon.items():
                needed.append(necessary(r,eps))
                ranks.append(dict(n=n,alpha=a,prep=prep,T=r["t"],epsilon=eps,necessary_end=needed[-1],
                                  necessary_path=max(needed),achievable_end=achievable([r],eps),
                                  achievable_path=achievable(prefix,eps)))
    write_csv(OUT/"reference_bonds.csv",ranks)
    return refs


def necessary(r,eps):
    ranks=[]
    for cut in r["schmidt"]:
        tail=np.sqrt(np.r_[np.cumsum(np.square(cut["s"][::-1]))[::-1],0.])
        ranks.append(int(np.flatnonzero(tail<=eps)[0]))
    return max(ranks)


def achievable(rlist,eps):
    common=set.intersection(*[{int(k) for k,d in r["bonds"].items() if d["odd_ttsvd"] is not None} for r in rlist])
    good=[c for c in common if max(r["bonds"][str(c)]["odd_ttsvd"] for r in rlist)<=eps]
    return min(good) if good else None


def thresholds(samples,refs):
    paths=defaultdict(dict)
    for r in samples:
        if r["status"]!="completed" or r["fixed"] or r["prep"]!="uniform":continue
        if r["method"] not in ("A-PCG","G-P"):continue
        # A T=8 job supplies every earlier observation. Duplicate shorter jobs share
        # identical observations/initial condition. Prefer the longest completed job.
        key=(r["n"],r["alpha"],r["method"],r["chi"],r["tol"])
        incumbent=paths[key].get(r["t"])
        if incumbent is None or r["stop"]>incumbent["stop"]:paths[key][r["t"]]=r
    configs=sorted(set((n,a,met) for n,a,met,chi,tol in paths))
    result=[]
    for n,a,met in configs:
        caps=sorted({c for nn,aa,m,c,tol in paths if (nn,aa,m,tol)==(n,a,met,1e-4)})
        stops=sorted(set(t for c in caps for t in paths[n,a,met,c,1e-4] if t>0))
        for T in stops:
            rt=[r for (nn,aa,prep,t),r in sorted(refs.items()) if (nn,aa,prep)==(n,a,"uniform") and t<=T]
            # Only include observations scheduled for these integrations.
            bytime={r["t"]:r for r in rt}
            times=[t for t in sorted(bytime) if t<=T]
            for eps in TARGETS:
                for metric in ("end","path"):
                    ts=[T] if metric=="end" else times
                    floor=max(necessary(bytime[t],eps) for t in ts)
                    achieved=achievable([bytime[t] for t in ts],eps)
                    attempted=[];passed=[];validated=[];refined=[];stable_missed=[];sensitive=[];missing=[]
                    for cap in caps:
                        def score(tol):
                            p=paths[n,a,met,cap,tol]
                            if all(t in p for t in ts):return max(p[t]["cp"] for t in ts)
                        baseline=score(1e-4)
                        if baseline is None:continue
                        attempted.append(cap)
                        if baseline<=eps:passed.append(cap)
                        # Tightest two available independently integrated local-error
                        # tolerances must both pass and differ by at most epsilon/4.
                        pair=[(tol,score(tol)) for tol in (1e-4,1e-5,1e-6)]
                        pair=[v for v in pair if v[1] is not None]
                        if len(pair)<2:
                            missing.append(cap);continue
                        refined.append(cap);v1,v2=pair[-2][1],pair[-1][1]
                        if abs(v1-v2)>eps/4 or (v1<=eps)!=(v2<=eps):
                            sensitive.append(cap)
                        elif max(v1,v2)<=eps:
                            validated.append(cap)
                        else:
                            stable_missed.append(cap)
                    if not attempted:continue
                    if validated:status="validated"
                    elif sensitive:status="time_sensitive"
                    elif missing and stable_missed:status="refined_miss_plus_missing"
                    elif missing:status="missing_refinement"
                    else:status="refined_grid_missed"
                    result.append(dict(n=n,alpha=a,method=met,T=T,metric=metric,epsilon=eps,
                                       smallest_validated=min(validated) if validated else None,
                                       smallest_coarse=min(passed) if passed else None,
                                       necessary=floor,achievable_tested=achieved,
                                       tested=" ".join(map(str,attempted)),refined=" ".join(map(str,refined)),
                                       validated_caps=" ".join(map(str,validated)),
                                       stable_missed_caps=" ".join(map(str,stable_missed)),time_sensitive_caps=" ".join(map(str,sensitive)),
                                       missing_refinement_caps=" ".join(map(str,missing)),status=status))
    write_csv(OUT/"bonds.csv",result)


def verification():
    with (OUT/"endpoints.csv").open() as f:ends=list(csv.DictReader(f))
    with (OUT/"bonds.csv").open() as f:bonds=list(csv.DictReader(f))
    regular=[r for r in ends if r["method"] in ("A-PCG","G-P") and r["prep"]=="uniform"
             and float(r["fixed"])==0 and r["status"]=="completed"]
    baseline={(int(r["n"]),float(r["alpha"]),int(r["chi"]),r["method"]):r for r in regular
              if float(r["stop"])==8 and float(r["tol"])==1e-4}
    cold=[r for r in ends if r["method"]=="G-P0" and r["status"]=="completed"]
    changes=[abs(float(r["endpoint_cp"])-float(baseline[int(r["n"]),float(r["alpha"]),int(r["chi"]),"G-P"]["endpoint_cp"]))
             for r in cold if (int(r["n"]),float(r["alpha"]),int(r["chi"]),"G-P") in baseline]
    core=[r for r in bonds if float(r["T"])==8 and float(r["epsilon"])==.001 and float(r["alpha"]) in (.15,.44,.8)]
    key_fields=("n","alpha","method","metric","smallest_validated","smallest_coarse","necessary","achievable_tested","status")
    data=dict(archives=len(ends),statuses=Counter(r["status"] for r in ends),ref_files=len(list((OUT/"references").glob("*.gz"))),
              method_counts=Counter(r["method"] for r in ends),sizes=Counter(r["n"] for r in ends),
              failed_reasons=Counter(r["stopped_reason"] for r in ends if r["status"]=="failed"),
              numerical_root_sign=dict(max_negative=max(float(r["max_negative"]) for r in ends),
                                       max_forbidden=max(float(r["max_forbidden"]) for r in ends),
                                       max_trace_drift=max(float(r["max_trace_drift"]) for r in ends)),
              matched_cold_starts=len(changes),max_cold_start_endpoint_error_change=max(changes,default=None),
              core_epsilon_001_T8=[{k:r[k] for k in key_fields} for r in core],
              timing_caveat="wall times measured during concurrent jobs; see separate process RSS and timing controls")
    (OUT/"verification.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    thresholds(summarize(),ref_tables())
    verification()
