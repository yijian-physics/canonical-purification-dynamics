"""Render matched-grid root accuracy, branch diagnostics and refinement figures."""
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .summary import read
from .trajectory import Case

RESULTS = Path(__file__).with_name("results")
SW = Case("swssb","I",6,4,40,8.,alpha=.44)
SPIN = Case("s120","II",4,16,48,.5,start=.001)
PUMP = replace(SPIN,model="fermion")
LOCAL = Case("swssb_local","I",8,4,2,.5,alpha=.44)
COLORS = {"A0":"#345995","I":"#c35415","II":"#007d68","E0":"#7d56a3","EII":"#3b86ba","A+":"#81483d"}
MARKERS = {"A0":"o","I":"s","II":"^","E0":"D","EII":"v","A+":"P"}


def setup(ax,title,ylabel,positive_time=False,linthresh=None):
    ax.set_title(title,loc="left",fontweight="medium")
    ax.set_ylabel(ylabel)
    if positive_time:
        ax.set_xscale("log")
    if linthresh is not None:
        ax.set_yscale("symlog",linthresh=linthresh,linscale=.65)
    ax.grid(axis="y",lw=.5,color="#d2d6db")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def zero_marks(ax,x,y,color):
    """Exact zeros have a baseline tick. Subthreshold nonzero data retain their values."""
    mask=np.flatnonzero(np.asarray(y)==0)
    if len(mask):
        mark=mask[::max(1,len(mask)//8)]
        ax.plot(np.asarray(x)[mark],np.zeros(len(mark)),"|",color=color,ms=5,clip_on=False)


def thin_log_ticks(ax):
    ticks=[t for t in ax.get_yticks() if ax.get_ylim()[0]<=t<=ax.get_ylim()[1]]
    if len(ticks)>9:
        ax.set_yticks(([0.] if 0 in ticks else [])+[t for t in ticks if t>0][::2])


def series(case,positive=False):
    rows=read(case)
    return [r for r in rows if not positive or r["time"]>0]


def missed(row):
    force=any(s["force"].get("status") not in ("converged","proposal","two_anchor_proposals",None)
              for s in row.get("stages",[]))
    hybrid=row.get("certificate",{}).get("within_requested_bound") is False
    return force or hybrid


def path(ax,rows,key,arm,*,index=0):
    x=np.array([r["time"] for r in rows])
    y=np.array([r["metrics"][key] for r in rows])
    color=COLORS[arm]
    ax.plot(x,y,color=color,lw=1.5,label=arm)
    zero_marks(ax,x,y,color)
    # Stagger the shapes across coincident trajectories so all arm identities survive.
    inds=np.unique(np.r_[np.arange(index,len(x),max(6,len(x)//5)),len(x)-1])
    for idx in inds:
        ax.plot(x[idx],y[idx],marker=MARKERS[arm],ms=4.3,mew=1,color=color,
                mfc="white" if missed(rows[idx]) else color,linestyle="none")


def overview():
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.3),layout="constrained")
    arms=("A0","I","II","E0","EII","A+")
    for k,(ax,case,title) in enumerate(zip(axes,(SW,SPIN,PUMP),
            ("SWSSB ring, 6 sites, χ = 4","S120, 4 sites, χ = 16","Fermion pump, 4 sites, χ = 16"))):
        for i,arm in enumerate(arms):
            path(ax,series(replace(case,arm=arm),positive=k>0),"cp_error",arm,index=i)
        setup(ax,title,"Canonical-root error",positive_time=k>0,linthresh=1e-7)
        ax.set_xlabel("Physical time")
        ax.set_ylim(bottom=0.)
    handles=[Line2D([],[],color=COLORS[a],marker=MARKERS[a],label="A+ (density assisted)" if a=="A+" else a)
             for a in arms]
    handles.append(Line2D([],[],color=".3",marker="o",markerfacecolor="white",ls="none",
                          label="Flagged force or A+ endpoint"))
    fig.legend(handles=handles,ncols=4,loc="outside lower center",frameon=False,fontsize=9)
    fig.savefig(RESULTS/"root_trajectories.png",dpi=175)
    plt.close(fig)


def diagnoses():
    fig,axes=plt.subplots(2,3,figsize=(12.8,7.3),layout="constrained")
    color_cp,color_abs="#4a517c","#d4741c"
    for k,(case,title) in enumerate(((SW,"SWSSB, I"),(SPIN,"S120, II"))):
        rows=series(case,positive=k==1)
        t=np.array([r["time"] for r in rows])
        metrics=[r["metrics"] for r in rows]
        ax=axes[k,0]
        for key,label,color,style in (("cp_error","Stored signed root",color_cp,"-"),("abs_error","Absolute root",color_abs,"--")):
            vals=[m[key] for m in metrics]
            ax.plot(t,vals,color=color,ls=style,label=label)
            zero_marks(ax,t,vals,color)
        setup(ax,title,"Distance to exact canonical root",positive_time=k==1,linthresh=1e-5)
        ax.legend(frameon=False,fontsize=8)
        ax=axes[k,1]
        for key,label,color,style in (("negative_norm","Negative-part norm","#973d61","-"),
                                    ("witness_distance","Witness distance","#3d8270","--")):
            vals=[m[key] for m in metrics]
            ax.plot(t,vals,color=color,ls=style,label=label)
            zero_marks(ax,t,vals,color)
        if k==0:
            ax.plot(t,[m["even_weight"] for m in metrics],color="#222222",label="Even-sector weight",lw=1.4)
        setup(ax,title,"Norm or probability" if k==0 else "Frobenius norm",positive_time=k==1,linthresh=1e-8)
        ax.legend(frameon=False,fontsize=8)
        ax=axes[k,2]
        stages=[s for r in rows for s in r.get("stages",[])]
        if k==0:
            values=[s["force"]["residual_abs"] for s in stages]
            labels=("Ambient inversion residual","After tangent projection")
            used=[s["force"]["used_ambient_residual_abs"] for s in stages]
        else:
            numerator="projected_residual_abs"
            values=[s["force"][numerator] for s in stages]
            labels=("Projected residual, cap 100","Projected residual, cap 240")
            more=[s for r in series(replace(case,maxiter=240),positive=True) for s in r.get("stages",[])]
            used=[s["force"][numerator] for s in more]
        ts=np.array([s["time"] for s in stages])
        other=ts if k==0 else np.array([s["time"] for s in more])
        ax.plot(ts,values,color="#934c34",label=labels[0],lw=1.2)
        ax.plot(other,used,color="#3d8396",label=labels[1],lw=1.2,ls="--")
        def flags(grid,data,color):
            ix=[i for i,s in enumerate(grid) if s["force"]["status"]!="converged"]
            ax.plot([grid[i]["time"] for i in ix],[data[i] for i in ix],"o",mfc="white",mec=color,ms=2.9)
        flags(stages,values,"#934c34")
        if k:flags(more,used,"#3d8396")
        setup(ax,title,"Absolute Sylvester residual",positive_time=k==1,linthresh=1e-14)
        ax.legend(frameon=False,fontsize=8)
        for a in axes[k]:
            a.set_xlabel("Physical time")
            a.set_ylim(bottom=0.)
            thin_log_ticks(a)
    fig.savefig(RESULTS/"sign_sector_solver.png",dpi=175)
    plt.close(fig)


def refinements():
    fig,axes=plt.subplots(2,2,figsize=(10.1,7.6),layout="constrained")
    def line(ax,base,arms,inputs,parameter,xvalues,style="-",label_suffix=""):
        for arm in arms:
            c=replace(base,arm=arm)
            endpoints=[read(replace(c,**{parameter:value}))[-1] for value in inputs]
            y=[r["metrics"]["cp_error"] for r in endpoints]
            ax.plot(xvalues,y,label=arm+label_suffix,ls=style,color=COLORS[arm])
            for i,(xv,yv) in enumerate(zip(xvalues,y)):
                ax.plot(xv,yv,marker=MARKERS[arm],ms=5,ls="none",color=COLORS[arm],
                        markerfacecolor="white" if missed(endpoints[i]) else COLORS[arm])
    ax=axes[0,0]
    for chi,style in ((4,"-"),(8,"--")):
        line(ax,replace(SW,chi=chi),["E0"],[40,80,160,320],"steps",[40,80,160,320],style,f", χ = {chi}")
    line(ax,SW,["I","II"],[40,80,160],"steps",[40,80,160])
    setup(ax,"SWSSB, 6 sites at t = 8","Final canonical-root error")
    ax.set_xlabel("Number of uniform steps")
    ax=axes[0,1]
    for v in ("I","II","E0"):
        line(ax,LOCAL,[v],[4,8,16],"chi",[4,8,16])
    ends=[read(replace(LOCAL,chi=chi))[-1]["metrics"] for chi in (4,8,16)]
    ax.plot([4,8,16],[e["chi_error_floor"] for e in ends],":x",color=".25",label="Schmidt lower bound")
    ax.plot([4,8,16],[e["normalized_tt_svd_error"] for e in ends],"--+",color="#bf8336",label="Reference TT-SVD")
    setup(ax,"SWSSB local relaxation, 8 sites at t = 0.5","Final canonical-root error",linthresh=1e-7)
    ax.set_ylim(bottom=0.)
    ax.set_xlabel("Maximum root bond")
    for ax,base,title in ((axes[1,0],SPIN,"S120, 4 sites, χ = 16"),(axes[1,1],PUMP,"Fermion pump, 4 sites, χ = 16")):
        line(ax,base,["A0","I","II","E0","EII"],[24,48,96],"steps",[24,48,96])
        setup(ax,title,"Final canonical-root error")
        ax.set_xlabel("Intervals after opening (geometric mesh)")
    for ax,ticks in zip(axes.flat,([40,80,160,320],[4,8,16],[24,48,96],[24,48,96])):
        ax.set_xscale("log",base=2)
        ax.set_xticks(ticks,labels=[str(x) for x in ticks])
        if ax!=axes[0,1]:
            ax.set_yscale("log")
        ax.legend(frameon=False,ncols=2,fontsize=8)
    fig.savefig(RESULTS/"bond_time_refinement.png",dpi=175)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.size":10,"axes.titlesize":11,"font.family":"DejaVu Sans",
                         "axes.spines.top":False,"axes.spines.right":False})
    overview()
    diagnoses()
    refinements()


if __name__=="__main__":
    main()
