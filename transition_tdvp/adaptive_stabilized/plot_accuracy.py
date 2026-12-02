"""Accuracy at common observations and interventions at earlier numerical failures."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .experiments import design, load_case, historical_case, OUT
from ..exact_solver_comparison.summary import read

COLORS=("#155f78","#cc6326","#764a93","#32804b")
CASES={c.name:c for c in design()}


def axis_style(ax):
    ax.grid(visible=True,which="major",color="#cbd4d8",linewidth=.6)
    ax.set_axisbelow(True)
    ax.spines[["right","top"]].set_visible(False)


def series(ax,rows,metric,label,color,style="-",markers=False):
    pts=[(r["time"],r["metrics"][metric]) for r in rows if r["metrics"].get(metric) is not None]
    t,y=zip(*pts)
    ax.plot(t,y,style,color=color,label=label,linewidth=1.6,
            marker="o" if markers else None,markevery=max(len(t)//15,1),markersize=3)


def observed(key):
    return [r for r in load_case(CASES[key]) if r.get("observation") and "metrics" in r]


def accuracy():
    fig,axes=plt.subplots(2,3,figsize=(12,6.3),layout="constrained",sharex="col")
    for j,(model,old,new) in enumerate([("swssb","I","sw_pcg"),("s120","II","s120_pcg"),
                                        ("fermion","A0","fermion_pcg")]):
        previous=read(historical_case(model,old))
        for i,(metric,title) in enumerate([("cp_error","Signed root error"),("density_trace_error","Density trace norm error")]):
            ax=axes[i,j]
            series(ax,previous,metric,old+" fixed",COLORS[1],"--")
            series(ax,observed(new),metric,"S-PCG",COLORS[0],markers=True)
            if i==0:
                series(ax,previous,"abs_error",old+" absolute root",COLORS[2],":")
            ax.set_yscale("symlog",linthresh=1e-6)
            ax.set_ylim(bottom=0)
            if not j: ax.set_ylabel(title)
            if i==1: ax.set_xlabel("Physical time")
            else: ax.set_title({"swssb":"SWSSB · 6 sites, bond 4","s120":"S120 · 4 sites, bond 16",
                               "fermion":"Fermion · 4 sites, bond 16"}[model])
            axis_style(ax)
            if i==0: ax.legend(fontsize=8,loc="best",frameon=False)
    fig.savefig(OUT/"primary_accuracy.png",dpi=170)
    plt.close(fig)


def interventions():
    fig,grid=plt.subplots(2,2,figsize=(10,6.8),layout="constrained")
    ax=grid[0,0]
    for key,label,color in [("sw_dav_unrestricted","Unrestricted",COLORS[1]),("sw_dav_support","Odd support",COLORS[0])]:
        series(ax,observed(key),"even_weight",label,color)
    ax.set_yscale("symlog",linthresh=1e-12)
    ax.set(xlabel="Time",ylabel="Even-sector weight",title="SWSSB · fixed Davidson predictor")
    ax.legend(frameon=False)
    ax=grid[0,1]
    rows=read(historical_case("s120","II"))
    for metric,label,color in [("cp_error","Signed root",COLORS[1]),("abs_error","Absolute root",COLORS[0]),("negative_norm","Negative part",COLORS[2])]:
        series(ax,rows,metric,label,color)
    ax.set(xlim=(.04,.15),xlabel="Time",title="S120 · onset of signed-root error")
    ax.set_yscale("symlog",linthresh=1e-6)
    ax.legend(frameon=False,fontsize=8)
    ax=grid[1,0]
    frozen=[json.loads(l) for l in (OUT/"frozen.jsonl").read_text().splitlines()]
    for row in frozen:
        if "same_state_budget_refinement" in row:
            cells=row["same_state_budget_refinement"]
            ax.plot([c["cap"] for c in cells],[c["relative"] for c in cells],"o-",label=f'{row["model"]}, t={row["time"]:.4f}')
    ax.set(yscale="log",xlabel="Maximum LSMR iterations",ylabel="Relative Galerkin force error",
           title="Same-input force refinement")
    ax.legend(frameon=False,fontsize=8)
    ax=grid[1,1]
    guarded=read(historical_case("s120","II-active"))
    for metric,label,color in [("witness_distance","Witness distance",COLORS[2]),("negative_norm","Negative part",COLORS[1])]:
        series(ax,guarded,metric,label,color)
    repairs=[r for r in guarded if r.get("witness_fit",{}).get("repair_accepted")]
    for idx,r in enumerate(repairs):
        ax.axvline(r["time"],label="Applied repair" if idx==0 else None,color=COLORS[0],ls="--")
    ax.set(yscale="symlog",xlabel="Time",title="S120 · earlier three-step active guard")
    ax.set_yscale("symlog",linthresh=1e-10)
    ax.legend(frameon=False,fontsize=8)
    for a in (grid[0,0],grid[0,1],grid[1,1]): a.set_ylim(bottom=0)
    for a in grid.ravel(): axis_style(a)
    fig.savefig(OUT/"interventions.png",dpi=170)
    plt.close(fig)


def refinement():
    import csv
    from .experiments import summarize
    fig,axs=plt.subplots(1,3,figsize=(12,3.9),layout="constrained")
    ax=axs[0]
    counts=(40,80,160,320)
    fixed=[summarize(CASES[f"sw_chi8_fixed_{k}"]) for k in counts]
    widths=8/np.array(counts)
    for k,t,c in (("cp_error","Final",COLORS[0]),("max_observed_cp","Observation peak",COLORS[1])):
        ax.loglog(widths,[r[k] for r in fixed],"o-",label=t,color=c)
    ax.loglog(widths, fixed[0]["cp_error"]*(widths/widths[0])**2,"k:",label="Quadratic")
    ax.set(xlabel="Fixed time step",ylabel="Signed root error",title="SWSSB · 6 sites, bond 8")
    ax=axs[1]
    for label,color in (("s120",COLORS[2]),("fermion",COLORS[0])):
        arms=[label+"_tight",label+"_pcg",label+"_loose"]
        ax.loglog([1e-5,1e-4,1e-3],[summarize(CASES[arm])["max_observed_cp"] for arm in arms],
                  "o-",color=color,label=label)
    ax.set(xlabel="Local tolerance",ylabel="Peak error at observations",title="Coherent models · 4 sites, bond 16")
    ax=axs[2]
    with (OUT/"scan"/"endpoints.csv").open() as f:
        scan=list(csv.DictReader(f))
    for rate,color in ((.15,COLORS[3]),(.44,COLORS[1]),(.8,COLORS[2])):
        r=sorted((v for v in scan if v["n"]=="12" and float(v["alpha"])==rate and v["task"]=="uniform" and float(v["tol"])==1e-4),key=lambda v:int(v["chi"]))
        ax.semilogy([int(v["chi"]) for v in r],[float(v["final_cp"]) for v in r],"o-",markersize=3,label=f"α={rate:g}",color=color)
    ax.set(xlabel="Total root bond cap",ylabel="Final root error",title="SWSSB · 12 sites, diagonal sector")
    for ax in axs:
        axis_style(ax)
        ax.legend(frameon=False,fontsize=8)
    fig.savefig(OUT/"convergence.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    accuracy()
    interventions()
    refinement()
