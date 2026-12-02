"""Generate three-model trajectory, support and reference panels from deposited results."""
import csv
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .general import OUT,Case,LOG,load_case

DIR=OUT.parent/"figures"
COLORS={"S-PCG":"#116b81","S-II-P":"#bf4f1c","E-A":"#495c45","E-II":"#825582","S-II":"#666666"}
MODELS=("swssb","fermion","s120")
TITLES=("SWSSB ring","Fermion pump","Commuting spin jumps")


def rows(case):
    f=LOG/(case.name+".jsonl.gz")
    return load_case(f) if f.exists() else []


def finish(fig,name):
    DIR.mkdir(exist_ok=True)
    fig.savefig(DIR/(name+".png"),dpi=170,bbox_inches="tight")
    plt.close(fig)


def cp_time():
    fig,axs=plt.subplots(2,3,figsize=(12,6.8),layout="constrained")
    for j,(m,label) in enumerate(zip(MODELS,TITLES)):
        for i in range(2):
            ax=axs[i,j]
            c=(4,8)[i] if j==0 else (2,16)[i]
            n=6 if j==0 else 4
            for arm in ("S-PCG","S-II-P","E-A","E-II"):
                exact=arm.startswith("E-")
                mesh="fixed" if exact else "adaptive"
                stop=8 if j==0 else (2. if i and not exact else .5)
                if j==0 and i and not exact:stop=8
                rr=rows(Case(m,n,c,arm,stop=stop,mesh=mesh))
                obs=[v for v in rr if v.get("observation") and "metrics" in v and v["time"]>0]
                if not obs:continue
                times=[v["time"] for v in obs];val=[max(1e-12,v["metrics"]["cp_error"]) for v in obs]
                ax.plot(times,val,ls={"S-PCG":"-","S-II-P":"--","E-A":":","E-II":"-."}[arm],color=COLORS[arm],label=arm,lw=2 if not exact else 1.5)
                k=np.argmax(val)
                ax.plot(times[k],val[k],".",color=COLORS[arm],ms=5)
                if rr[-2]["kind"]!="accepted":ax.plot(times[-1],val[-1],"x",color=COLORS[arm],ms=7)
            ax.set(title=f"{label}   N={n}, χ={c}",xlabel="Physical time",yscale="log")
            if j:ax.set_xscale("log")
            if j==0:ax.set_ylabel("Signed global CP error")
            ax.grid(alpha=.23)
    axs[0,0].legend(fontsize=8,ncol=2)
    fig.suptitle("Root error over time  •  adaptive iterative arms and common-grid exact-force controls",fontsize=13)
    finish(fig,"cp_error_vs_time")


def bond():
    fig,axs=plt.subplots(2,3,figsize=(12,6.8),layout="constrained")
    reprs=[json.loads(l) for l in open(OUT/"coherent_representation.jsonl")]
    for ax,m,n,t in zip(axs.flat,("swssb","fermion","s120","swssb","fermion","s120"),(6,4,4,8,5,5),(8.,.5,.5,8.,.5,.5)):
        if m=="swssb":
            rr=[json.loads(l) for l in gzip.open(OUT/f"ring/references/uniform-{n}-0.44.jsonl.gz","rt")]
            ref=next(o["bonds"] for o in rr if o["t"]==t)
            vals=[(int(k),v["floor"],v["odd_ttsvd"]) for k,v in ref.items() if v["odd_ttsvd"] is not None and int(k)<=16]
            f=OUT/"ring"/"endpoints.csv"
            if f.exists():
                for a in ("A-PCG","G-P"):
                    with open(f) as stream:
                        rr=list(csv.DictReader(stream))
                    measurements=sorted((int(r["chi"]),float(r["endpoint_cp"]),float(r["peak_observations"])) for r in rr if r["method"]==a and r["prep"]=="uniform" and int(r["n"])==n and float(r["alpha"])==.44 and float(r["stop"])==t and r["endpoint_cp"] and r["tol"]=="0.0001" and float(r["fixed"])==0)
                    if measurements:
                        c,y,z=zip(*measurements)
                        color=COLORS["S-PCG" if a=="A-PCG" else "S-II-P"]
                        ax.plot(c,y,"o-",color=color,ms=4)
                        ax.plot(c,z,":",color=color,lw=2)
        else:
            vals=[(r["cap"],r["floor"],r["normalized_ttsvd"]) for r in reprs if r["n"]==n and r["model"]==m and r["time"]==t and r["cap"]<=16]
        for arm in (() if m=="swssb" else ("S-PCG","S-II-P")):
            final=[];path=[]
            for c in (2,4,8,16):
                spec=Case(m,n,c,arm,stop=(2. if c==16 and n==4 else .5),mesh="adaptive" if n==4 else "fixed")
                r=rows(spec)
                if not r:continue
                o=[v for v in r if v.get("observation") and "metrics" in v and v["time"]<=t]
                if o[-1]["time"]!=t:
                    ax.scatter(c,1.3,marker="x",s=30,color=COLORS[arm]);final.append((c,np.nan));path.append((c,np.nan));continue
                final.append((c,o[-1]["metrics"]["cp_error"]))
                path.append((c,max(v["metrics"]["cp_error"] for v in o)))
            if final:
                ax.plot(*zip(*final),"o-",color=COLORS[arm],label=arm+" end",ms=4)
                ax.plot(*zip(*path),":",color=COLORS[arm],label=arm+" path",lw=2)
        if vals:
            x,low,upper=zip(*sorted(vals))
            ax.plot(x,np.maximum(low,1e-12),"k--",label="Schmidt bound")
            ax.plot(x,np.maximum(upper,1e-12),"s-",color="#92958d",ms=3,label="TT-SVD")
        ax.set(title=f"{TITLES[MODELS.index(m)]}   N={n}, T={t:g}",yscale="log",ylim=(1e-6,2),xlabel="Root bond cap")
        ax.grid(alpha=.2)
    axs[0,0].set_ylabel("Global error");axs[1,0].set_ylabel("Global error")
    handles,labels=axs[0,1].get_legend_handles_labels()
    handles.append(Line2D([],[],color="#333333",marker="x",linestyle="none"));labels.append("Stopped before T")
    fig.legend(handles,labels,ncol=4,loc="outside lower center",fontsize=8)
    finish(fig,"error_vs_bond")


def witness():
    hist=json.load(open(OUT/"baseline_checks.json"))["fixed"]
    fig,axs=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    for i,r in enumerate(hist[:4]):
        col=i//2
        metrics=("even_weight","negative_norm")[col]
        o=r["trajectory"]
        label=("Historical unrestricted","Odd support","Historical LSMR","Exact projected")[i]
        axs[0,col].plot([v["time"] for v in o],[max(v[metrics],1e-16) for v in o],label=label)
    for j,m in enumerate(("fermion","s120")):
        ax=axs[1,j]
        for a in ("S-PCG","S-II-P"):
            rr=rows(Case(m,4,16,a,stop=2.,mesh="adaptive"))
            o=[v for v in rr if "metrics" in v and v["time"]>0]
            ax.plot([v["time"] for v in o],[max(v["metrics"]["witness_distance"],1e-16) for v in o],label=a,color=COLORS[a],ls="-" if a=="S-PCG" else "--")
            for v in o:
                if any(p["opening"] for p in v["paths"]):ax.plot(v["time"],max(v["metrics"]["witness_distance"],1e-16),"^",color=COLORS[a],ms=5)
                if any(p["repair"] for p in v["paths"]):ax.plot(v["time"],max(v["metrics"]["witness_distance"],1e-16),"s",color=COLORS[a],ms=4)
        ax.set(xscale="log",ylabel="Witness distance")
    for ax,title in zip(axs.flat,("SWSSB   N=6, χ=4","S120   N=4, χ=16","Fermion pump   N=4, χ=16","S120   N=4, χ=16")):
        ax.set(title=title,xlabel="Physical time",yscale="log");ax.grid(alpha=.22);ax.legend(fontsize=8)
    axs[0,0].set_ylabel("Even-sector weight");axs[0,1].set_ylabel("Negative-part norm")
    finish(fig,"support_and_witness")


def entanglement():
    refs=[json.loads(l) for l in gzip.open(OUT/"coherent_reference.jsonl.gz","rt")]
    fig,axs=plt.subplots(2,3,figsize=(12,6.3),layout="constrained")
    for j,m in enumerate(MODELS):
        sizes=(6,8,12,16,20) if j==0 else ((4,6,8,12,16,24,32) if j==1 else (4,6,8,10))
        for i,t in enumerate((.04,.5,2.) if j else (0.,2.,8.)):
            yy=[]
            for n in sizes:
                if not j:
                    rr=[json.loads(l) for l in gzip.open(OUT/f"ring/references/uniform-{n}-0.44.jsonl.gz","rt")]
                    r=next(z for z in rr if z["t"]==t)
                    yy.append(r["schmidt"][n//2-1]["S1"])
                else:
                    r=next(z for z in refs if z["model"]==m and z["time"]==t and z["n"]==n)
                    yy.append(r["cuts"][n//2-1]["entropy"])
            axs[0,j].plot(sizes,yy,"o-",label=f"t={t:g}",ms=4)
        n=sizes[-1]
        if not j:
            for t,style in ((0.,":"),(8.,"-")):
                r=next(z for z in rr if z["t"]==t)
                for key,label in (("full_exterior_cmi","full exterior"),("local","local window")):
                    v=r[key];x=sorted(v,key=int)
                    axs[1,j].plot([int(k) for k in x],[max(v[k] if key!="local" else v[k]["cmi"],1e-15) for k in x],ls=style,marker=".",label=f"{label}, t={t:g}")
        else:
            for t in (.04,.5,2.):
                r=next(z for z in refs if z["model"]==m and z["n"]==n and z["time"]==t)
                x=sorted(r["cmi"],key=int)
                axs[1,j].plot([int(k) for k in x],[max(r["cmi"][k],1e-15) for k in x],".-",label=f"t={t:g}")
        axs[0,j].set(title=TITLES[j],xlabel="Number of sites",ylabel="Central-cut CP entropy (nats)")
        axs[1,j].set(title=f"N={n}",xlabel="Buffer length",ylabel="CMI (nats)",yscale="log")
    for ax in axs.flat:ax.legend(fontsize=7);ax.grid(alpha=.2)
    finish(fig,"entanglement_cmi")


if __name__=="__main__":
    cp_time();bond();witness();entanglement()
