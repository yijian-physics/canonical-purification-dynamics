"""Make the calibration figures from stored roots' scored diagnostics."""
import gzip
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE=Path(__file__).parent
DATA=BASE/"results"/"certificate_calibration"
FIG=BASE/"figures"
TEAL="#007f75"
RED="#ae3f36"
BLUE="#315987"
GRAY="#667480"


def load(model,n,chi,alpha,arm):
    with gzip.open(DATA/("_".join(map(str,(model,n,chi,alpha,arm)))+".json.gz"),"rt") as f:
        return json.load(f)


def trajectories():
    fig,axs=plt.subplots(2,3,figsize=(10.6,6.2),layout="constrained")
    specifications=[("fermion",4,16,.44,"Fermion pump"),("s120",4,16,.44,"S120 spin"),("swssb",6,4,.44,"SWSSB ring")]
    for j,(model,n,chi,alpha,label) in enumerate(specifications):
        runs=[load(model,n,chi,alpha,arm) for arm in ("S-II-P","S-PCG")]
        axs[0,j].set_title(f"{label}   $N={n}$, $\\chi={chi}$")
        for ix,r in enumerate(runs):
            rows=r["rows"];t=[v["time"] for v in rows]
            for i,(actual,upper) in enumerate([("observed_cp","cp_bound"),("observed_density_l1","density_bound")]):
                ax=axs[i,j]
                for key,c,name in [(actual,BLUE,"Independent error"),(upper,RED,"Defect upper bound")]:
                    y=np.array([v[key] for v in rows]);mode="S-II-P" if ix==0 else "S-PCG"
                    opts=dict(color=c,label=f"{name}, {mode}")
                    if ix==0:ax.plot(t,y,**opts,linewidth=1.9)
                    else:ax.plot(t,y,**opts,linestyle="none",marker="o",markerfacecolor="none",markersize=4,markevery=2)
        for i in range(2):
            ax=axs[i,j];ax.set_yscale("log");ax.set_xscale("log")
            if i==0:ax.axhline(.01,color=GRAY,lw=.7,ls=":")
            if i==1:ax.set_xlabel("Physical time")
            ax.grid(True,which="major",alpha=.21)
            ax.spines[["right","top"]].set_visible(False)
    axs[0,0].set_ylabel("Signed root error  (Frobenius)")
    axs[1,0].set_ylabel("Density error  (full trace norm)")
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(FIG/"certificate_trajectories.png",dpi=175);plt.close(fig)


def tightness():
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.6),layout="constrained")
    ax=axes[0];ref=json.loads((DATA/"refinement.json").read_text())
    for path,marker in (("exact_calibration","o"),("root_midpoint","s")):
        rows=[r for r in ref if r["path"]==path]
        for key,c in (("density",GRAY),("root",TEAL),("hermite",RED)):
            label={"density":"Linear density","root":"Linear root","hermite":"Cubic Hermite"}[key]
            if path=="root_midpoint" and key!="hermite":continue
            extra="exact endpoints" if path=="exact_calibration" else "numerical endpoints"
            ax.loglog([r["h"] for r in rows],[r["integrals"][key] for r in rows],color=c,marker=marker,
                      markersize=4,ls="-" if path=="exact_calibration" else "--",label=f"{label}, {extra}")
    ax.set(xlabel="Step width",ylabel="Integrated defect upper bound",title="Commuting qubit refinement")
    ax.legend(fontsize=8,frameon=False)
    ax=axes[1];labels=["Fermion pump","S120 spin","SWSSB ring"]
    cases=[("fermion",4,16,.44),("s120",4,16,.44),("swssb",6,4,.44)]
    x=np.arange(3);width=.18
    for j,(k,l,c) in enumerate([("bernstein_over_integral","Bernstein / quadrature",GRAY),
                 ("trace_bound_over_exact_bernstein","Native / dense trace",BLUE),
                 ("integral_over_actual_density","Integral / density error",TEAL),
                 ("gap_free_conversion","Square-root conversion",RED)]):
        scores=[load(*case,"S-II-P")["rows"][-1]["ratios"][k] for case in cases]
        ax.bar(x+(j-1.5)*width,scores,width,label=l,color=c)
    ax.set(xticks=x,xticklabels=labels,ylabel="Ratio",yscale="log",ylim=(.85,36),title="Sources of endpoint certificate slack")
    ax.legend(fontsize=8,frameon=False,loc="upper center",ncol=2,bbox_to_anchor=(.5,-.10))
    for ax in axes:
        ax.grid(True,axis="y",which="major",alpha=.20);ax.set_axisbelow(True)
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(FIG/"certificate_tightness.png",dpi=175);plt.close(fig)


if __name__=="__main__":
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.titlesize":11})
    trajectories();tightness()
