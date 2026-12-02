"""Plot the matched hybrid endpoint and witness-fit controls from saved trajectories."""
from dataclasses import replace
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .run import cases, RESULTS
from .summary import read


def main():
    controls = [c for c in cases("hybrid_controls") if c.arm=="A0+target"]
    figure, axes = plt.subplots(2,2,figsize=(10,7.6))
    colors = ["#37598c","#ae502f","#337662","#693f76"]
    variants = ["A0","A0+target","A+-predictor","A+"]
    style = ["-", "--","-.", ":"]
    titles={"swssb":"SWSSB, six spins, bond 4","s120":"S120, four sites, bond 16",
            "fermion":"Fermion, four sites, bond 16"}
    handles=[]
    for ax, case in zip(axes.flat,controls):
        for arm,color,ls in zip(variants,colors,style):
            rows=[r for r in read(replace(case,arm=arm)) if r["kind"]=="step"]
            t=[r["time"] for r in rows]
            err=[r["metrics"]["cp_error"] for r in rows]
            line,=ax.plot(t,err,ls=ls,color=color,lw=1.8)
            if ax is axes[0,0]:
                handles.append(line)
        ax.set(xlabel="physical time",ylabel="canonical-root error",title=titles[case.model])
        if case.model!="swssb":
            ax.set_xscale("log")
        # All plotted smooth endpoint errors are nonzero.
        ax.set_yscale("log")
    ax = axes[1,1]
    s120=next(c for c in controls if c.model=="s120")
    endpoints=[r for r in read(replace(s120,arm="II")) if r["kind"]=="step"]
    ax.plot([r["time"] for r in endpoints],[r["metrics"]["witness_distance"] for r in endpoints],
            color="#37598c",label="stored factor distance")
    ax.plot([r["time"] for r in endpoints],[r["metrics"]["negative_norm"] for r in endpoints],
            color="#ae502f",linestyle="--",label="unrestricted optimum")
    frozen=[json.loads(line) for line in (RESULTS/"frozen_witness.jsonl").read_text().splitlines()]
    rows=[r for r in frozen if r["model"]=="s120" and r["kind"]=="endpoint"]
    ax.scatter([r["time"] for r in rows], [r["exact"]["fitted_distance"] for r in rows],
               marker="o",s=34,edgecolor="#693f76",facecolor="none",label="exact Newton fit")
    ax.set(xlabel="physical time",ylabel="Frobenius distance",title="S120, Algorithm II, 100-iteration cap")
    ax.set_xscale("log")
    ax.set_yscale("symlog",linthresh=1.e-6)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8,loc="upper left",frameon=False)
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    figure.legend(handles,["A0", "A0 + hybrid endpoint", "A+ predictor alone", "A+"],
                  ncol=4,loc="lower center",frameon=False)
    figure.tight_layout(rect=(0,.045,1,1))
    figure.savefig(RESULTS/"hybrid_witness.png",dpi=160)
    plt.close(figure)


if __name__=="__main__":
    main()
