"""Publication figures from the diagonal ring archives and derived tables."""
import gzip
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from .ring_reference import OUT,CORE
from .ring_analysis import read

ARMS=("A-PCG","G-P")
COLORS=("#146399","#c85515")
RATES=("#39658b","#973d6a","#2a815f")
FIG=OUT/"figures"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelsize":9,
                     "axes.spines.top":False,"axes.spines.right":False,"figure.dpi":130,"savefig.dpi":180})


def save(fig,name):
    tmp=FIG/(name+f".{os.getpid()}.partial")
    fig.savefig(tmp,format="png",bbox_inches="tight",pad_inches=.12);plt.close(fig)
    os.replace(tmp,FIG/(name+".png"))


def paths(e,s,z,refs):
    fig,axes=plt.subplots(2,3,figsize=(10,5.6),constrained_layout=True,sharex=True,sharey=True)
    for i,n in enumerate((8,14)):
        for ax,a in zip(axes[i],CORE):
            for m,col in zip(ARMS,COLORS):
                q=s[(s.n==n)&(s.alpha==a)&(s.method==m)&(s.chi==4)&(s.tol==1e-4)&(s.fixed==0)&(s.stop==8)&(s.prep=="uniform")]
                ax.plot(q.t,q.cp,"o-",c=col,ms=3,label=m)
            ax.set(title=f"N = {n}, α = {a:g}",xlabel="Time",ylabel="Root error" if a==.15 else "")
    axes[0,0].legend();save(fig,"cp_error_vs_time")

    fig,axes=plt.subplots(2,3,figsize=(10,6),constrained_layout=True,sharey=True)
    for i,n in enumerate((10,14)):
        for ax,a in zip(axes[i],CORE):
            q=e[(e.n==n)&(e.alpha==a)&(e.stop==8)&(e.tol==1e-4)&(e.fixed==0)&(e.prep=="uniform")].sort_values("chi")
            for m,col in zip(ARMS,COLORS):
                r=q[q.method==m];ax.plot(r.chi,r.endpoint_cp,"o-",c=col,ms=3,label=m+" end")
                ax.plot(r.chi,r.peak_observations,"x:",c=col,ms=4,label=m+" path")
            r=refs[n,a,8.]["bonds"]
            for y,style,label in (("floor","--","Schmidt tail"),("odd_ttsvd","s-","Odd TT-SVD")):
                data=[(int(c),v[y]) for c,v in r.items() if int(c)<=32 and v[y] is not None]
                x,yv=zip(*data);ax.plot(x,np.maximum(yv,2e-8),style,ms=2.5,color=".32" if label=="Odd TT-SVD" else "k",label=label)
            ax.set(yscale="log",ylim=(2e-8,.8),title=f"N = {n}, α = {a:g}",xlabel="Root bond cap",ylabel="Root error" if a==.15 else "")
    axes[0,0].legend(fontsize=6,ncol=2);save(fig,"error_vs_bond")

    fig,axes=plt.subplots(2,3,figsize=(10,5.7),constrained_layout=True,sharex=True,sharey="row")
    for i,eps in enumerate((.01,.001)):
        for ax,a in zip(axes[i],CORE):
            q=z[(z.alpha==a)&(z.epsilon==eps)&(z["T"]==8)]
            nn=sorted({n for n,aa,t in refs if aa==a and t==8.})
            from .ring_analysis import necessary,achievable
            ax.plot(nn,[necessary(refs[n,a,8.],eps) for n in nn],"k--",label="Necessary at T")
            dd=[(n,achievable([refs[n,a,8.]],eps)) for n in nn]
            ax.plot(*zip(*[(n,c) for n,c in dd if c is not None]),"s",color=".55",ms=4,label="Odd TT-SVD at T")
            for m,col,off in zip(ARMS,COLORS,(-.14,.14)):
                for metric,mk,fill in (("end","o",col),("path","^","none")):
                    v=q[(q.method==m)&(q.metric==metric)].dropna(subset=["smallest_validated"])
                    ax.plot(v.n+off,v.smallest_validated,mk,color=col,mfc=fill,ms=5,label=m+" "+metric)
                cens=q[(q.method==m)&(q.metric=="end")&q.smallest_validated.isna()]
                ax.scatter(cens.n+off,[max(map(int,str(cs).split())) for cs in cens.tested],marker="x",color=col,s=16)
            ax.set(title=f"α = {a:g}, ε = {eps:g}",xlabel="Sites",ylabel="Bond at T = 8" if a==.15 else "",xticks=(6,10,14,18,20))
    axes[0,0].legend(fontsize=6,ncol=2);save(fig,"bond_scaling")


def bond_time(z,refs):
    from .ring_analysis import necessary
    fig,axes=plt.subplots(2,3,figsize=(10,5.7),constrained_layout=True,sharex=True,sharey="row")
    for i,eps in enumerate((.01,.001)):
        for ax,n in zip(axes[i],(8,12,14)):
            times=(.2,.5,1.,2.,4.,6.,8.)
            ax.plot(times,[necessary(refs[n,.44,t],eps) for t in times],"k--",label="Necessary at t")
            for m,col,off in zip(ARMS,COLORS,(-.027,.027)):
                for metric,sty,fill in (("end","o-",col),("path","^:","none")):
                    v=z[(z.n==n)&(z.method==m)&(z.alpha==.44)&(z.epsilon==eps)&(z.metric==metric)&(z["T"]<=8)]
                    ax.plot(v["T"]+off,v.smallest_validated,sty,c=col,ms=4,mfc=fill,label=m+" "+metric)
            ax.set(title=f"N={n}, ε={eps:g}",xlabel="Time",ylabel="Bond at α=0.44" if n==8 else "")
    axes[0,0].legend(fontsize=6,ncol=2);save(fig,"bond_time")

    fig,axes=plt.subplots(2,2,figsize=(9,6),constrained_layout=True,sharex=True)
    for ax,n in zip(axes.flat,(6,8,10,12)):
        aa=sorted(a for nn,a,t in refs if nn==n and t==8.)
        ax.plot(aa,[necessary(refs[n,a,8.],.001) for a in aa],"k--",label="Necessary at T")
        for m,col,off in zip(ARMS,COLORS,(-.003,.003)):
            v=z[(z.n==n)&(z.method==m)&(z.epsilon==.001)&(z.metric=="end")&(z["T"]==8)].sort_values("alpha")
            ax.plot(v.alpha+off,v.smallest_coarse,"x:",c=col,ms=4,label=m+" coarse")
            ax.plot(v.alpha+off,v.smallest_validated,"o",c=col,ms=4,label=m+" validated")
        ax.axvline(.44,c=".7",lw=.65);ax.set(title=f"N={n}",xlabel="Scrambling rate α",ylabel="Endpoint bond, ε=0.001")
    axes[0,0].legend(fontsize=6,ncol=2);save(fig,"critical_thresholds")


def critical(e,r):
    fig,axes=plt.subplots(2,2,figsize=(8.8,6.3),constrained_layout=True,sharex=True)
    for ax,n in zip(axes.flat,(6,8,10,12)):
        for m,col in zip(ARMS,COLORS):
            f=e[(e.n==n)&(e.prep=="uniform")&(e.chi==4)&(e.tol==1e-4)&(e.fixed==0)&(e.method==m)]
            q=f[f.stop==8].sort_values("alpha")
            ax.plot(q.alpha,q.endpoint_cp,"o-",ms=4,c=col,label=m+" T=8")
            q=f[f.stop>8].sort_values("alpha")
            ax.plot(q.alpha,q.endpoint_cp,"s:",c=col,ms=4,label=m+" near steady")
        ax.axvline(.44,c=".6",lw=.65);ax.set(title=f"N = {n}",xlabel="Scrambling rate α",ylabel="Endpoint root error")
    axes[0,0].legend(fontsize=7);save(fig,"critical_scan")


def discrepancy():
    d=pd.DataFrame(read(OUT/"frozen.jsonl.gz"))
    fig,axs=plt.subplots(2,3,figsize=(10,5.7),constrained_layout=True,sharex=True,sharey=True)
    alphas=(.15,.42,.44,.46,.8);ns=(6,8,10,12,14)
    for i,m in enumerate(ARMS):
        for ax,(t,cap) in zip(axs[i],((.2,4),(8.,4),(8.,8))):
            q=d[(d.method==m)&(d.t==t)&(d.chi==cap)&(d.stop>=t)].sort_values("stop")
            a=q.drop_duplicates(["n","alpha"],keep="last").pivot(index="n",columns="alpha",values="proj_relative").reindex(index=ns,columns=alphas)
            img=ax.imshow(a.clip(lower=1e-12),norm=LogNorm(vmin=1e-12,vmax=1),aspect="auto",cmap="magma",origin="lower")
            ax.set(xticks=range(len(alphas)),xticklabels=[str(x) for x in alphas],yticks=range(5),yticklabels=ns,
                   title=f"{m}, t = {t:g}, χ = {cap}",xlabel="Rate α",ylabel="Sites")
            for h in range(len(ns)):
                for j in range(len(alphas)):
                    if not np.isfinite(a.iloc[h,j]):ax.text(j,h,"×",ha="center",va="center",color=".5")
    fig.colorbar(img,ax=axs.ravel().tolist(),label="Relative projection-order difference",shrink=.8)
    save(fig,"projection_and_solver_errors")


def solver_plot():
    z=pd.read_json(OUT/"solver_controls.jsonl",lines=True)
    z=z[(z.n==8)&(z.chi==4)]
    order=("A-PCG","G-I","G-product","G-P","G-P0","G-LSMR")
    fig,axes=plt.subplots(1,2,figsize=(9,3.4),constrained_layout=True)
    for j,m in enumerate(order):
        d=z[z.solver==m].sort_values(["t","alpha","state_arm"])
        offset=np.linspace(-.16,.16,len(d))
        axes[0].scatter(j+offset,d.iterations,s=13,color="#27749b")
        vals=np.maximum(1e-15,d.radial_velocity_relative.values)
        axes[1].scatter(j+offset,vals,s=17,c=np.where(d.converged,"#27749b","#bf5326"))
    for ax in axes:ax.set_xticks(range(len(order)),order,rotation=25,ha="right")
    axes[0].set(ylabel="Iterations",title="Restricted ring, N=8, χ=4")
    axes[1].set(yscale="log",ylabel="Relative used-velocity error",title="Direct frozen reference")
    axes[1].legend(handles=[Line2D([],[],marker="o",ls="",color="#27749b",label="Forward guard passed"),
                             Line2D([],[],marker="o",ls="",color="#bf5326",label="Forward guard failed")],fontsize=7)
    save(fig,"solver_controls")


def info(refs):
    fig,axs=plt.subplots(2,2,figsize=(9,6.4),constrained_layout=True)
    for a,col in zip(CORE,RATES):
        ns=sorted({n for n,aa,t in refs if aa==a and t==8.})
        for y,style in (("S1","o-"),("S2","s:")):
            axs[0,0].plot(ns,[refs[n,a,8.]["schmidt"][n//2-1][y] for n in ns],style,c=col,ms=3,label=f"α={a} {y}")
        p=refs[20,a,8.]
        for ax,key,label in ((axs[0,1],"local","cmi"),(axs[1,0],"full_exterior_cmi",None),(axs[1,1],"local_two_site_ends",None)):
            rows=p[key];xx=sorted(map(int,rows));yy=[rows[str(v)][label] if label else rows[str(v)] for v in xx];ax.plot(xx,yy,"o-",ms=3,c=col,label=f"α={a}")
    axs[0,0].set(xlabel="Sites",ylabel="Mid-cut entropy (nats)",title="Finite time T = 8")
    for ax,ti in zip((axs[0,1],axs[1,0],axs[1,1]),("Local, one-site ends","Full exterior, parity retained","Local, two-site ends")):
        ax.set(xlabel="Buffer length (sites)",ylabel="CMI (nats)",title=ti+" · N=20")
    axs[0,0].legend(fontsize=7,ncol=2);axs[1,0].axhline(np.log(2),c=".5",ls="--",lw=1,label="Uniform odd, t=0");axs[1,0].legend(fontsize=7)
    save(fig,"entanglement_cmi")


if __name__=="__main__":
    FIG.mkdir(parents=True,exist_ok=True)
    refs={(r["n"],r["alpha"],r["t"]):r for path in (OUT/"references").glob("uniform-*.gz") for r in read(path)}
    e=pd.read_csv(OUT/"endpoints.csv");s=pd.read_csv(OUT/"observations.csv.gz");z=pd.read_csv(OUT/"bonds.csv")
    paths(e,s,z,refs);critical(e,refs);discrepancy();info(refs);bond_time(z,refs);solver_plot()
