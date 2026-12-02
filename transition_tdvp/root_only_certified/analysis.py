"""Aggregate every finite-chain trial and evaluate the pre-registered rule."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .ablations import OUT as LOG
from .ablations import design

ROOT=Path(__file__).parent;OUT=ROOT/"results";FIG=ROOT/"figures"
TARGETS=(.01,.001,.0001)


def records(path):
    with gzip.open(path,"rt") as f:return [json.loads(line) for line in f]


def write(name,rows):
    if not rows:return
    with (OUT/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def summarize(path):
    rows=records(path);spec=rows[0]["spec"];summary=rows[-1]
    if summary["kind"]!="summary":raise ValueError(path)
    accepts=[r for r in rows if r["kind"]=="accepted"]
    attempts=[r for r in rows if r["kind"] in ("accepted","rejected")]
    scores=[y for r in rows for y in r.get("scores",[])]
    last=scores[-1]
    strict_bounds=[r["trial_cp_bound"] for r in accepts if r["trial_cp_bound"] is not None]
    return dict(file=path.name,**spec,status=summary["status"],attained=summary["attained"],end=last["cp"],
        peak=summary["peak_observed_cp"],all_nodes_peak=summary["peak_internal_cp"],end_rho=last["rho1"],
        floor=last["floor"],negative=summary["peak_negative"],support=summary["peak_leakage"],
        offline_bound=last["cp_bound"],online_bound=strict_bounds[-1] if strict_bounds else None,
        sampled_bound=max(strict_bounds) if strict_bounds else summary["peak_bound"],
        accepts=len(accepts),rejects=len(attempts)-len(accepts),stages=sum(a["stages"] for a in attempts),
        fits=sum(a["witness_fits"] for a in attempts),iterations=sum(a["iterations"] for a in attempts),
        root_bond=max(s["real_X"] for s in scores),factor_bond=max(s["real_H"] for s in scores),
        force_bond=max((a["peak_solve_bond"] or 0 for a in attempts),default=0),
        solve_time=sum(a["numerical_seconds"] for a in attempts),
        strict_time=sum(a["certificate_seconds"] for a in attempts),
        offline_cert_time=summary["offline_certificate_seconds"],score_time=summary["observer_seconds"],
        cpu_process_peak_bytes=summary["process_highwater_bytes"],
        reason=",".join(rows[-2].get("reasons",[])) if summary["status"]=="censored" else "")


def key(r,skip=()):
    return (r["variant"].startswith("dark_"),)+tuple(r[k] for k in ("model","n","chi","arm","alpha","T","mesh","count","seed","strict","tol","held") if k not in skip)


def compatible(r,b,eps,f):
    if b["status"]!="completed" or r["status"]!="completed":return "censored"
    for metric in ("end","peak"):
        if (r[metric]<=eps)!=(b[metric]<=eps):return "different classification"
        if r[metric]-b[metric]>max(f*b[metric],f*eps,1e-10):return "excess error"
    if any(r[k]>b[k]+1e-7 for k in ("support","negative")):return "support/sign"
    if r["strict"] and (r["sampled_bound"]>r["strict"] or b["sampled_bound"]>b["strict"]):return "strict budget"
    return "passes pair"


def comparisons(rows):
    baselines={key(r):r for r in rows if r["variant"] in ("baseline","dark_baseline")}
    out=[]
    for r in rows:
        if r["variant"] in ("baseline","dark_baseline") or key(r) not in baselines:continue
        b=baselines[key(r)]
        for e in TARGETS:
            for f in (.05,.1,.2):
                out.append(dict(trial=r["file"],baseline=b["file"],model=r["model"],arm=r["arm"],
                    variant=r["variant"],mesh=r["mesh"],chi=r["chi"],T=r["T"],count=r["count"],held=r["held"],
                    target=e,fraction=f,result=compatible(r,b,e,f),end_delta=r["end"]-b["end"],
                    peak_delta=r["peak"]-b["peak"],relative_end_excess=(r["end"]-b["end"])/max(b["end"],1e-10)))
    return out


def classes(rows):
    ans=[]
    for r in rows:
        for e in TARGETS:
            complete=r["status"]=="completed";bound=r["sampled_bound"]
            ans.append(dict(file=r["file"],target=e,status=r["status"],actual_sampled_path=(r["peak"]<=e if complete else None),
                actual_all_stored=(r["all_nodes_peak"]<=e if complete else None),certified_sampled_path=bound<=e if complete else None,
                bound_status=("unfinished" if not complete else "certified" if bound<=e else "unresolved"),peak_bound=bound))
    return ans


def plots(rows,pairs):
    FIG.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(11,3.6),constrained_layout=True)
    for ax,m,T in zip(axes,("swssb","fermion","s120"),(.04,.008,.008)):
        for var,col in (("minimal","#30588a"),("telescope","#a54f13")):
            r=next((r for r in rows if r["model"]==m and r["T"]==T and r["strict"]==.001 and r["variant"]==var and r["arm"]=="S-II-P"),None)
            if r is None:continue
            rs=[a for a in records(LOG/r["file"]) if a["kind"]=="accepted"]
            if not rs:continue
            tt=[a["t"] for a in rs]
            label="Hermite" if var=="minimal" else "one-step channel"
            for style,ys,qty in (("-",[a["trial_cp_bound"] for a in rs],"bound"),("--",[a["scores"][-1]["cp"] for a in rs],"signed error"),(":",[a["scores"][-1]["rho1"] for a in rs],"density trace")):
                ax.semilogy(tt,np.maximum(1e-14,ys),style,c=col,label=label+" "+qty)
            if r["status"]=="censored":ax.plot(tt[-1],rs[-1]["trial_cp_bound"],"x",c=col,ms=9)
        xx=np.linspace(T/100,T,100);ax.plot(xx,.001*np.sqrt(xx/T),c=".5",lw=1,label="allocated CP budget")
        ax.set(xlabel="physical time",title=m,ylabel="error / upper bound");ax.grid(alpha=.2)
    axes[-1].legend(fontsize=6);fig.savefig(FIG/"strict_paths.png",dpi=155);plt.close(fig)
    models=("swssb","fermion","s120")
    variants=["passive","lazy","no_H","small_factor","growing_factor","one_newton","no_restart","hermitian","lazy_abs","safe_probe","absolute_repair","density_repair","identity","jacobi","lsmr","minimal"]
    selected=[p for p in pairs if p["fraction"]==.1 and p["target"]==.001 and p["mesh"]=="fixed"]
    fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True);grid=[]
    for v in variants:
        line=[]
        for m in models:
            for held in (False,True):
                data=[p for p in selected if p["variant"]==v and p["model"]==m and p["held"]==held]
                na=sum(p["result"]=="passes pair" for p in data)
                line.append(na/len(data) if data else np.nan)
                if data:ax.text(len(line)-1,len(grid),f"{na}/{len(data)}",ha="center",va="center",fontsize=7)
        grid.append(line)
    ax.imshow(grid,cmap="YlGn",vmin=0,vmax=1,aspect="auto",alpha=.65)
    ax.set(yticks=range(len(variants)),yticklabels=variants,xticks=range(6),xticklabels=[m+" "+s for m in models for s in ("train","held")],title="Fixed-grid paired equivalence at target 0.001")
    ax.tick_params(axis="x",rotation=25);fig.savefig(FIG/"ablations.png",dpi=155);plt.close(fig)
    prior=ROOT.parent/"spcg_galerkin_scaling"/"results"/"ring"
    with (prior/"reference_summary.csv").open() as f:ref=list(csv.DictReader(f))
    with (prior/"reference_bonds.csv").open() as f:bonds=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),constrained_layout=True)
    for a,col in ((.15,"#32795d"),(.44,"#b64e31"),(.8,"#3b699b")):
        rr=sorted([r for r in ref if r["prep"]=="uniform" and float(r["t"])==8 and float(r["alpha"])==a],key=lambda z:int(z["n"]))
        for ax,k,sty,lbl in ((axes[0],"full_cmi_1","-o","full exterior"),(axes[0],"interior_cmi_1","--s","local"),(axes[1],"distance_stationary_l1","-o","")):
            pp=[r for r in rr if r[k]]
            ax.semilogy([int(r["n"]) for r in pp],[max(1e-12,float(r[k])) for r in pp],sty,c=col,ms=3,label=f"{a:g} {lbl}")
        bb=sorted([r for r in bonds if r["prep"]=="uniform" and float(r["T"])==8 and float(r["alpha"])==a and float(r["epsilon"])==.001],key=lambda r:int(r["n"]))
        axes[2].plot([int(r["n"]) for r in bb],[int(r["necessary_end"]) for r in bb],"-o",c=col,ms=3,label=f"{a:g}")
    for ax,title,y in zip(axes,("CMI at time 8","Relaxation at time 8","Endpoint Schmidt obstruction"),("conditional mutual information","L1 to stationary","necessary rank at 0.001")):
        ax.set(title=title,xlabel="sites",ylabel=y);ax.grid(alpha=.2);ax.legend(fontsize=6)
    fig.savefig(FIG/"physical_geometry.png",dpi=155);plt.close(fig)


def main():
    rows=list(map(summarize,sorted(LOG.glob("*.jsonl.gz"))))
    pairs=comparisons(rows)
    write("ablation_summary.csv",rows);write("equivalence.csv",pairs);write("target_classifications.csv",classes(rows))
    plots(rows,pairs)
    print(len(rows),"trajectories",dict(Counter(r["status"] for r in rows)))


if __name__=="__main__":main()
