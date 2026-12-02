"""Rebuild common-horizon, strict-ledger, coverage and resource summaries and plots."""
import csv,gzip,json,hashlib,math
from functools import lru_cache
from pathlib import Path
import numpy as np
from .coherent_native import OUT
from .coherent_certify import DEST
from ..spcg_galerkin_scaling.coherent_reference import gaussian_spectra,spin_density_mpo
from ..evolution import psd_root
from factor_tdvp.tangent_solver import matrix,tn

EPS=(.01,.001,.0001)

def write_csv(name,rows):
    if not rows:return
    with (OUT.parent/name).open("w") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def get(path):
    with gzip.open(path,"rt") as f:return list(map(json.loads,f))

@lru_cache(None)
def bounds(model,n,t):
    if model=="fermion":cuts=gaussian_spectra(n,t)
    else:
        state=tn.to_interleaved(psd_root(matrix(spin_density_mpo(n,t))),n)
        cuts=[dict(top_schmidt=np.linalg.svd(state.reshape(4**j,-1),compute_uv=False),discarded_mass=0.) for j in range(1,n)]
    table=[]
    for e in EPS:
        ranks=[]
        for cut in cuts:
            sq=np.asarray(cut["top_schmidt"])**2
            tails=np.r_[np.cumsum(sq[::-1])[::-1],0.]+cut["discarded_mass"]
            allowed=np.flatnonzero(tails<=e**2)
            ranks.append(int(allowed[0]) if len(allowed) else len(sq)+1)
        table.append(max(ranks))
    return table

def analyze():
    rows=[];common=[];strict=[];coverage=[];cases=[]
    for path in sorted(OUT.glob("*.jsonl.gz")):
        m,*events=get(path);cfg=m["config"]
        key=path.name[:-9]
        states=[s for s in events if "score" in s]
        stages=[p for q in events for p in q.get("stages",[]) if "iterations" in p]
        certfile=DEST/path.name
        cmeta={};certs=[]
        if certfile.exists():cmeta,*certs=get(certfile)
        for c in certs:
            for backend,met in c["metrics"].items():
                coverage.append(dict(case=key,time=c["time"],backend=backend,cp=met["cp"],signed=c["actual_cp"],
                    density=met["cumulative"],density_actual=c["actual_l1"],increment=met["increment"],
                    seconds=met["seconds"],work=met["work"]))
        previous=0;peak=0.;cert_by_t={c["time"]:c for c in certs}
        for s in states:
            peak=max(peak,s["score"]["cp_high"])
            c=cert_by_t.get(s["t"],{}).get("metrics",{}).get("native",{})
            if s.get("common") or s["t"]==cfg["seed"]:
                common.append(dict(case=key,model=cfg["model"],n=cfg["n"],cap=cfg["chi"],arm=cfg["arm"],time=s["t"],
                   signed=s["score"]["cp"],gaussian_or_dense_upper=s["score"]["cp_high"],sampled_peak=peak,certificate=c.get("cp"),
                   negative=s["score"]["negativity"],absolute=s["score"]["abs_error"],density_l1=s["score"]["density_l1"]))
        for q in events:
            sc=q.get("certificate")
            if sc:strict.append(dict(case=key,checkpoint=q["t"],kind=q["kind"],width=q.get("width",q.get("trial_time",0)),**sc))
        last=states[-1]["score"];cend=certs[-1]["metrics"]["native"] if certs else {}
        row=dict(case=key,**cfg,strict_target=m.get("strict_target"),attained=m["attained"],completed=m["complete"],reason=m["reason"],
             actual_endpoint=last["cp"],actual_sampled_peak=peak,negative_max=max(s["score"]["negativity"] for s in states),
             absroot_endpoint=last["abs_error"],density_l1_endpoint=last["density_l1"],
             gaussian_or_dense_upper=last["cp_high"],root_realized=max(q["root_bond"] for q in states),
             work_peak=max((q["work_bond"] for q in stages),default=0),factor_bond=0,
             numerical_seconds=m["seconds"],score_seconds=m["score_seconds"],peak_process_mib=m["peak_process_mib"],
             accepted=m["accepted"],rejected=sum(q["kind"]=="rejected" for q in events),stage_count=len(stages),
             force_iterations=sum(q["iterations"] for q in stages),force_seconds=sum(q["seconds"] for q in stages),
             max_forward_bound=max((q["forward_step_bound"] for q in stages if q["ok"]),default=0.),
             max_velocity=max((q["velocity_norm"] for q in stages),default=0.),
             max_working_condition=max((1/q["lower"] for q in states if q.get("lower",0)>0),default=0.),
             min_cert_lower=min((q["lower"] for q in states if q.get("lower",0)>0),default=None),
             max_support_leak=max((q.get("sign",{}).get("leak",0.) for s in events for q in s.get("stages",[])),default=0.),
             certificate_endpoint=cend.get("cp"),certificate_time=cmeta.get("seconds"),physical_cert_endpoint=cend.get("cumulative"),
             peak_cert_work=max((c["metrics"]["native"]["work"] for c in certs),default=0),
             numerical_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             snapshots_sha256=cmeta.get("snapshots_sha256"),certified_count=len(certs))
        rows.append(row)
        cases.append((row,states,certs))
    write_csv("coherent_cases.csv",rows);write_csv("coherent_checkpoints.csv",common)
    write_csv("coherent_coverage.csv",coverage);write_csv("coherent_strict.csv",strict)
    # Same predeclared physical grid and seed when comparing root caps.
    rank=[]
    for model in ("s120","fermion"):
        for arm in ("S-PCG","S-II-P"):
            pool=[(r,ss,cc) for r,ss,cc in cases if r["n"]==4 and r["model"]==model and r["arm"]==arm and
                    r["stop"]==.5 and r["ratio"]==.25 and r["seed"]==.001 and r["metric"]=="product"]
            for t in (.02,.1,.5):
                obs=[(r,ss,cc,next((p for p in ss if p["t"]==t),None)) for r,ss,cc in pool]
                for i,e in enumerate(EPS):
                    ok=[r["chi"] for r,ss,cc,p in obs if p and max(s["score"]["cp_high"] for s in ss if s["t"]<=t)<=e]
                    end=[r["chi"] for r,ss,cc,p in obs if p and p["score"]["cp_high"]<=e]
                    strict_caps=[r["chi"] for r,ss,cc,p in obs if p and any(c["time"]==t for c in cc)
                         and all(c["metrics"]["native"]["cp"] is not None and c["metrics"]["native"]["cp"]<=e for c in cc if c["time"]<=t)]
                    necessary=bounds(model,4,t)[i]
                    rank.append(dict(model=model,arm=arm,time=t,epsilon=e,necessary_cut_rank=necessary,sampled_path_cap=min(ok,default=None),
                               endpoint_cap=min(end,default=None),certified_path_cap=min(strict_caps,default=None),
                               path_ratio=min(ok)/necessary if ok else None))
    write_csv("coherent_rank.csv",rank)
    compare=[]
    for r,states,cc in cases:
        if r["n"]!=4 or r["chi"]!=16 or r["stop"]!=.02 or r["ratio"]!=.25:continue
        base,ref,bc=next(q for q in cases if q[0]["model"]==r["model"] and q[0]["arm"]==r["arm"] and
                         q[0]["n"]==4 and q[0]["chi"]==16 and q[0]["stop"]==.5 and q[0]["ratio"]==.25)
        pre=[p for p in ref if p["t"]<=.02]
        bc=[c for c in bc if c["time"]<=.02]
        match=[p["t"] for p in pre]==[p["t"] for p in states]
        e0=max(p["score"]["cp_high"] for p in pre);e1=r["actual_sampled_peak"]
        f0=pre[-1]["score"]["cp_high"];f1=r["gaussian_or_dense_upper"]
        b0=max((c["metrics"]["native"]["cp"] for c in bc if c["metrics"]["native"]["cp"] is not None),default=None)
        b1=max((c["metrics"]["native"]["cp"] for c in cc if c["metrics"]["native"]["cp"] is not None),default=None)
        for eps in EPS:
            classification=(f1<=eps)==(f0<=eps) and (e1<=eps)==(e0<=eps)
            outcomes={}
            for frac in (.05,.1,.2):
                outcomes["equivalent_at_"+str(frac)]=bool(match and classification and
                         f1-f0<=max(frac*f0,.1*eps,1e-9) and e1-e0<=max(frac*e0,.1*eps,1e-9) and
                         r["negative_max"]<=base["negative_max"]+1e-7 and r["max_support_leak"]<=base["max_support_leak"]+1e-7)
            compare.append(dict(case=r["case"],baseline=base["case"],epsilon=eps,same_grid=match,
                  final=f1,baseline_final=f0,peak=e1,baseline_peak=e0,endpoint_ratio=f1/max(f0,1e-16),
                  peak_ratio=e1/max(e0,1e-16),bound_peak=b1,baseline_bound_peak=b0,
                  both_certified=bool(b0 is not None and b1 is not None and max(b0,b1)<=eps and match),
                  seconds=r["numerical_seconds"],baseline_seconds_to_common_t=pre[-1]["numerical_s"],**outcomes))
    write_csv("coherent_ablation.csv",compare)
    plot(cases,rank)
    bad_hash=[]
    for r in rows:
        key=r["case"]
        actual=hashlib.sha256((OUT/(key+".npz")).read_bytes()).hexdigest()
        if actual!=r["snapshots_sha256"]:bad_hash.append(key)
    strict_fails=[q for q in strict if q["kind"] in ("accepted","opening") and not q["ok"]]
    native=[q for q in coverage if q["backend"]=="native"]
    empirical=dict(cases=len(rows),complete=sum(q["completed"] for q in rows),
        censored=sum(not q["completed"] for q in rows),numerical_checkpoints_excluding_vacuum=sum(q["accepted"] for q in rows),
        native_intervals=len(native),unresolved_native_sign=sum(q["cp"] is None for q in native),
        checked_backends=len(coverage),max_signed_error_minus_bound=max(q["signed"]-q["cp"] for q in coverage if q["cp"] is not None),
        max_density_error_minus_bound=max(q["density_actual"]-q["density"] for q in coverage),
        mismatched_snapshot_hashes=bad_hash,strict_accepted_budget_violations=len(strict_fails))
    (OUT.parent/"coherent_audit.json").write_text(json.dumps(empirical,indent=2)+"\n")
    return rows,coverage

def plot(cases,rank):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12,6.4),layout="constrained")
    for i,model in enumerate(("s120","fermion")):
        for r,states,certs in cases:
            if r["n"]!=4 or r["model"]!=model or r["metric"]!="product" or r["seed"]!=.001:continue
            if r["stop"]==2 and r["chi"]==16 and r["ratio"]==.33:
                t=[s["t"] for s in states[1:]]
                marker="." if r["arm"]=="S-PCG" else "+"
                axes[i,0].loglog(t,[s["score"]["cp_high"] for s in states[1:]],marker,ms=4,label=r["arm"])
                if certs:axes[i,0].loglog([c["time"] for c in certs],[c["metrics"]["native"]["cp"] for c in certs],
                            lw=.9,ls="--" if r["arm"]=="S-PCG" else ":",label=r["arm"]+" bound")
            if r["stop"]==.5 and r["ratio"]==.25 and r["attained"]==.5:
                axes[i,1].scatter([r["chi"]],[r["actual_sampled_peak"]],marker="o" if r["arm"]=="S-PCG" else "x",
                                  color="tab:blue" if r["arm"]=="S-PCG" else "tab:orange")
        for arm,symbol in (("S-PCG","o"),("S-II-P","x")):
            rr=[q for q in rank if q["model"]==model and q["arm"]==arm and q["time"]==.5 and q["path_ratio"] is not None]
            if rr:axes[i,2].semilogx([q["epsilon"] for q in rr],[q["path_ratio"] for q in rr],symbol,label=arm)
        axes[i,0].set_ylabel(model+" signed root error");axes[i,1].set_yscale("log")
        axes[i,0].legend(fontsize=7);axes[i,1].set_ylabel("sampled peak error");axes[i,2].set_ylabel("tested cap / cut lower bound")
        for ax in axes[i]:ax.grid(alpha=.2)
    for a,lab in zip(axes[-1],("physical time","stored cap","target at T=0.5")):a.set_xlabel(lab)
    f=OUT.parent.parent/"figures";f.mkdir(exist_ok=True);fig.savefig(f/"coherent_native.png",dpi=165);plt.close(fig)

if __name__=="__main__":
    r,c=analyze()
    print(len(r),"cases,",len(c),"coverage comparisons")
    print("worst computed density minus bound",max((v["density_actual"]-v["density"] for v in c),default=0.))
    print("worst signed error minus bound",max((v["signed"]-v["cp"] for v in c if v["cp"] is not None),default=0.))
