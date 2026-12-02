"""Summarize frozen measurements at matched attained accuracy and regenerate the solver figure."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .frozen_comparison import OUT


METRICS=("lsmr","identity","product","jacobi")
NAMES={"lsmr":"LSMR","identity":"CG","product":"Product PCG","jacobi":"Jacobi PCG"}
COLORS={"lsmr":"#363d48","identity":"#447cac","product":"#bc551f","jacobi":"#378772"}


def read(file):
    return [json.loads(l) for l in (OUT/file).read_text().splitlines()]


def table(rows):
    entries=[]
    for r in rows:
        for metric in METRICS:
            trials=[j for j in r["iteration_ladder"] if j["metric"]==metric]
            fallback=trials[0]["method"] in ("same_lsmr_fallback","resolved_lsmr_fallback")
            if trials[0]["method"]=="same_lsmr_fallback":trials=[j for j in r["iteration_ladder"] if j["metric"]=="lsmr"]
            for eps in (1e-3,1e-6,1e-9):
                hit=next((j for j in trials if j["common_radial_error"]["relative"]<=eps),None)
                entry=dict(file=r["file"],model=r["model"],n=r["n"],alpha=r["alpha"],cap=r["cap"],
                           time=r["time"],input_arm=r["arm"],provenance=r["provenance"],metric=metric,
                           target=eps,status="attained" if hit else "censored",fallback=fallback)
                if hit:
                    entry.update(budget=hit["budget"],iterations=hit["iterations"],
                        relative_used_velocity_error=hit["common_radial_error"]["relative"],
                        relative_true_residual=hit["true_projected_residual"]["relative"])
                entries.append(entry)
    keys="file model n alpha cap time input_arm provenance metric target status fallback budget iterations relative_used_velocity_error relative_true_residual".split()
    with (OUT/"matched_force_accuracy.csv").open("w") as f:
        w=csv.DictWriter(f,keys,lineterminator="\n");w.writeheader();w.writerows(entries)


def plots(rows):
    native=read("native_frozen_costs.jsonl")
    cross=read("ring_quantum_cross.jsonl")
    fig,axes=plt.subplots(2,3,figsize=(13.7,7.9),layout="constrained")
    ax,bx,cx,dx,ex,fx=axes.flat
    specs=[("fermion",4,2),("fermion",5,4),("s120",4,2),("s120",5,4)]
    for (model,n,cap),color,symbol in zip(specs,("#326193","#7a4395","#b65321","#368175"),("o","s","^","D")):
        subset=sorted((r for r in rows if (r["model"],r["n"],r["cap"])==(model,n,cap) and
            r["arm"]=="S-II-P" and "_0.0001_" in r["file"]),key=lambda r:r["time"])
        ax.semilogy([r["time"] for r in subset],[r["projection_common_radial"]["relative"] for r in subset],
                    marker=symbol,label=f"{'Pump' if model=='fermion' else 'S120'}  {n}, {cap}",color=color)
    ax.set(xlabel="Time",ylabel="Relative used-velocity difference",title="Projection order on accepted roots")
    ax.legend(title="Model, N, χ",fontsize=7,title_fontsize=7)
    for n,cap,color,symbol in [(6,4,"#8395ab","o"),(6,8,"#659c98","s"),(8,4,"#a35519","o"),(8,8,"#3977a3","s")]:
        subset=sorted((r for r in cross if r["n"]==n and r["cap"]==cap),key=lambda r:r["alpha"])
        bx.semilogy([r["alpha"] for r in subset],[max(1e-16,r["E_A_vs_diag_EII"]/r["EII_used_norm"]) for r in subset],
            color=color,marker=symbol,label=f"{n}, {cap}")
    bx.set(xlabel="SWSSB rate α",ylabel="Relative used-velocity difference",title="Odd ring at t = 2, reference resets")
    bx.legend(title="N, χ",fontsize=7,title_fontsize=7)
    for key,symbol,color in [("current","o","#477b99"),("historical","^","#a85439")]:
        subset=[r for r in rows if r["provenance"]==key]
        cx.loglog([r["projected_condition"] for r in subset],
            [max(1e-16,next(j for j in r["iteration_ladder"] if j["metric"]=="lsmr" and j["budget"]==100)["common_radial_error"]["relative"]) for r in subset],
            symbol,ms=3.5,alpha=.65,label="Accepted" if key=="current" else "Historical",color=color)
    cx.set(xlabel="Resolved condition number of K",ylabel="Relative used-velocity error",title="LSMR at a 100-iteration budget")
    cx.legend(fontsize=7)
    failed=next(r for r in rows if r["file"]=="s120_II_midpoint_0.0673499.npz")
    for metric in METRICS:
        cases=[j for j in failed["iteration_ladder"] if j["metric"]==metric]
        dx.loglog([j["budget"] for j in cases],[j["common_radial_error"]["relative"] for j in cases],marker="o",
                  markersize=3,color=COLORS[metric],label=NAMES[metric])
    dx.set(xlabel="Iteration budget",ylabel="Relative used-velocity error",title="Historical S120 midpoint, t ≈ 0.06735")
    dx.legend(fontsize=7)
    native=[r for r in native if r["tolerance"]==1e-7]
    subset=[r for r in native if r["metric"]=="product"]
    pos=np.arange(len(subset))
    labels=[f"{'Pump' if r['model']=='fermion' else r['model'].upper()}\n{r['n']}, {r['cap']}" for r in subset]
    for j,metric in enumerate(METRICS):
        subset=[r for r in native if r["metric"]==metric]
        xs=pos+(.16*j-.24)
        ex.bar(xs,[r["iterations"] for r in subset],width=.16,color=COLORS[metric],label=NAMES[metric])
        fx.semilogy(pos,[r["matvec_seconds"]/max(r["matvecs"],1)*1e3 for r in subset],
                    color=COLORS[metric],marker="o",ms=3,label=NAMES[metric])
    ex.set(xticks=pos,xticklabels=labels,ylabel="Iterations",xlabel="Model, N, χ",title="Tensor solves at requested rtol = 10⁻⁷")
    ex.legend(fontsize=7)
    fx.set(xticks=pos,xticklabels=[f"{label}\n{r['peak_measured_bond']}" for label,r in zip(labels,subset)],
           ylabel="Mean K action (ms)",xlabel="Model, N, χ and peak work bond",title="Native contraction cost")
    fx.legend(fontsize=7)
    for index,a in enumerate(axes.flat):
        a.grid(axis="y",which="major",alpha=.22)
        a.text(-.15,1.09,chr(65+index),transform=a.transAxes,weight="bold",size=12)
        a.tick_params(labelsize=8)
        a.spines[["top","right"]].set_visible(False)
        a.title.set_fontsize(10)
    folder=OUT.parent/"figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/"projection_and_solver_errors.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    data=read("force_comparisons.jsonl")
    table(data)
    plots(data)
