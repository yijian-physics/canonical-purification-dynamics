"""Figures from committed tabular summaries, without accessing the numerical solver."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .ring_analysis import R,refs

OUT=R.parent/"figures"


def main():
    obs=pd.read_csv(R/"ring_observations.csv");cases=pd.read_csv(R/"ring_cases.csv");threshold=pd.read_csv(R/"ring_thresholds.csv")
    base=obs[(obs.alpha==.44)&(obs["mesh"]=="new")&(obs.prep=="uniform")&(obs.adaptive=="fixed")&(obs.metric=="product")
             &(obs.guard=="residual")&(~obs.warm)]
    fig,axes=plt.subplots(2,2,figsize=(10,7.5),constrained_layout=True)
    for arm,mark in (("A","o"),("G","s")):
        for cap in (4,8,12):
            r=base[(base.n==8)&(base["T"]==8)&(base.chi==cap)&(base.h==.05)&(base.arm==arm)]
            q=r[r.t>0]
            if len(q):axes[0,0].plot(q.t,q.cp,marker=mark,ms=3,ls="--" if arm=="A" else "-",label=f"{arm}, χ={cap}")
    axes[0,0].set(xlabel="Time",ylabel="Signed root error",yscale="log",title="Eight sites, rate 0.44");axes[0,0].legend(ncol=2,fontsize=8)
    q=base[(base.n==6)&(base["T"]==8)&(base.chi==8)&(base.h==.2)&(base.arm=="G")&(base.t>0)]
    for field,label in (("cp","Signed root error"),("density_l1","Density trace error"),("cp_cert","Root certificate"),("density_cert","Density certificate")):
        axes[0,1].plot(q.t,q[field],marker=".",label=label)
    axes[0,1].set(yscale="log",xlabel="Time",ylabel="Distance / upper bound",title="Six sites, full bond");axes[0,1].legend(fontsize=8)
    sub=threshold[(threshold.t==8)&(threshold.epsilon==.001)&(threshold.metric=="endpoint")&(threshold.arm=="G")]
    for rate,sty in ((.15,"tab:blue"),(.44,"tab:red"),(.8,"tab:green")):
        q=sub[sub.alpha==rate].sort_values("n")
        sizes=range(6,21,2)
        floors=[]
        for n in sizes:
            cuts=refs(n,rate,"uniform")[8.]["schmidt"]
            floors.append(max(next(i for i in range(1,len(c["s"])+1) if np.linalg.norm(c["s"][i:])<=.001) for c in cuts))
        axes[1,0].plot(sizes,floors,ls="--",color=sty,alpha=.65)
        axes[1,0].plot(q.n,q.smallest_observed,marker="o",mfc="white",ls="",color=sty,label=f"α={rate:g}")
        axes[1,0].scatter(q.n,q.smallest_time_refined,marker="s",s=13,color=sty,zorder=3)
    axes[1,0].set(xlabel="Sites",ylabel="Paired-site bond",title="T=8, Galerkin endpoint error ≤0.001");axes[1,0].legend(fontsize=8)
    q=threshold[(threshold.t==8)&(threshold.epsilon==.001)&(threshold.metric=="endpoint")&(threshold.alpha==.44)]
    for arm,marker in (("A","o"),("G","s")):
        z=q[q.arm==arm].dropna(subset=["refined_over_necessary"]).sort_values("n")
        axes[1,1].plot(z.n,z.refined_over_necessary,ls="-" if arm=="G" else "--",marker=marker,ms=9 if arm=="A" else 5,mfc="none" if arm=="A" else None,label=arm)
    axes[1,1].axhline(1,color="black",ls=":",lw=.8)
    axes[1,1].set(xlabel="Sites",ylabel="Refined cap / necessary cut rank",title="Finite tested caps, α=0.44");axes[1,1].legend(fontsize=8)
    for a in axes.ravel():a.grid(which="major",alpha=.2)
    fig.savefig(OUT/"ring_native.png",dpi=160);plt.close(fig)

    fig,ax=plt.subplots(1,3,figsize=(12.3,3.6),constrained_layout=True)
    z=cases[(cases.n==8)&(cases.alpha==.46)&(cases.chi==4)&(cases.arm=="G")&(cases["T"]==.5)&(cases.adaptive=="fixed")&(cases.guard=="residual")]
    labels=[r.metric+(" warm" if r.warm else "") for _,r in z.iterrows()]
    ax[0].barh(labels,z.iterations);ax[0].set(xlabel="Total iterations",title="Held-out rate 0.46")
    ax[1].barh(labels,z.force_seconds);ax[1].set(xlabel="Force time (s)",title="Ten force evaluations")
    z=cases[(cases.arm=="G")&(cases["T"]==8)&(cases.alpha==.44)&(cases.chi.isin([8,12,20,24,28]))&(cases.status=="completed")
            &(cases["mesh"]=="new")&(cases.h.isin([.05,.1]))&(cases.achieved_endpoint<=.001)].sort_values(["n","h"]).drop_duplicates("n")
    ax[2].plot(z.n,z.numerical_seconds,marker="o",label="Evolution")
    ax[2].plot(z.n,z.observer_seconds,marker="s",label="Independent scorer")
    if z.certificate_replay_seconds.notna().any():ax[2].scatter(z.n,z.certificate_replay_seconds,marker="x",label="Certificate replay")
    ax[2].set(yscale="log",xlabel="Sites",ylabel="Seconds",title="T=8, measured endpoint ≤0.001");ax[2].legend(fontsize=8)
    fig.savefig(OUT/"ring_cost.png",dpi=160);plt.close(fig)


if __name__=="__main__":main()
