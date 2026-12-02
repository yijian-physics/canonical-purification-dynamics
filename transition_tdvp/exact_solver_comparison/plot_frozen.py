"""Draw normed force discrepancies on identical saved states."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RESULTS = Path(__file__).with_name("results")


def plot():
    rows = [json.loads(s) for s in (RESULTS/"frozen_forces.jsonl").read_text().splitlines()]
    fig, axes = plt.subplots(1,2,figsize=(9.5,4.1),sharey=True,layout="constrained")
    series = [
        ("frame", r"$P_T S_X^+ R$ vs. exact Galerkin", "#595959", "d"),
        ("Davidson", "Davidson vs. exact ambient TDVP", "#2472a5", "o"),
        ("LSMR", "LSMR vs. exact Galerkin", "#b04424", "s"),
        ("PCG", "PCG vs. exact ambient TDVP", "#1d815d", "^"),
    ]
    for ax,(model,title) in zip(axes,[("swssb","Six-spin SWSSB, bond 4"),("s120","Four-spin S120, bond 16")]):
        subset=sorted((r for r in rows if r["model"]==model and r["arm"] in ("I","II")),key=lambda r:r["time"])
        for backend, label, color, marker in series:
            times, values, failed=[], [], []
            for r in subset:
                times.append(r["time"])
                if backend=="frame":
                    metric=r["comparisons"]["F1_F2"]; flag=False
                elif backend=="LSMR":
                    metric=r["comparisons"]["F2_F3"]; flag=r["force_backends"][backend]["audit"]["status"]!="converged"
                else:
                    report=r["force_backends"][backend]
                    metric=report["actual_velocity_vs_E0"]; flag=report["audit"]["status"]!="converged"
                values.append(metric["relative"]); failed.append(flag)
            ax.plot(times,values,color=color,linewidth=1,alpha=.75)
            for xx,yy,flag in zip(times,values,failed):
                ax.plot(xx,yy,marker=marker,ms=5.5,color=color,mfc="white" if flag else color,linestyle="none")
        ax.set_title(title)
        ax.set_xlabel("Physical time of checkpoint")
        ax.set_yscale("symlog",linthresh=1e-14)
        if model=="s120": ax.set_xscale("log")
        ax.grid(alpha=.22,axis="y")
    axes[0].set_ylabel("Relative force difference")
    handles=[Line2D([],[],color=c,marker=m,label=l,linewidth=1) for _,l,c,m in series]
    fig.legend(handles=handles,loc="outside lower center",ncols=2,frameon=False,fontsize=8.5)
    fig.savefig(RESULTS/"frozen_force_errors.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    plot()
