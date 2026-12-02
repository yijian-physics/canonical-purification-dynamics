"""Overlay exact-rational bounds with independently scored native trajectories."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .ring_native import OUT,Case,load
from .analysis import records


def main():
    fig,ax=plt.subplots(1,2,figsize=(9,3.7),constrained_layout=True)
    rates=[]
    for p in sorted((OUT.parent/"rational_ring").glob("*.json")):
        data=json.loads(p.read_text());folder=OUT/data["case"];c=Case(**load(folder)[0]["case"])
        if c.n!=6 or c.arm!="G" or c.T!=8 or c.chi!=8:continue
        rr=data["rows"];scored=folder/"score.jsonl.gz"
        actual=records(scored) if scored.exists() else []
        line,=ax[0].semilogy([r["t"] for r in rr],[max(1e-12,float(r["cp_upper"])) for r in rr],label=f"h={c.h:g} bound")
        pts=[r for r in actual if "cp" in r]
        if pts:
            ax[0].semilogy([r["t"] for r in pts],[max(1e-12,r["cp"]) for r in pts],"--",c=line.get_color())
        if abs(rr[-1]["t"]-8)<1e-10:
            rates.append((c.h,float(rr[-1]["cp_upper"]),max((r["cp"] for r in pts),default=None)))
    rates.sort()
    if rates:
        ax[1].loglog([r[0] for r in rates],[r[1] for r in rates],"-o",label="formal bound")
        pts=[r for r in rates if r[2] is not None]
        ax[1].loglog([r[0] for r in pts],[r[2] for r in pts],"--s",label="peak stored error")
    for a in ax:
        a.axhline(.0001,color=".4",ls=":",lw=1,label="target 0.0001");a.grid(alpha=.25);a.legend(fontsize=7)
    ax[0].set(title="Exact audit of stored six-site roots",xlabel="physical time",ylabel="signed CP error or upper bound",ylim=(1e-8,.04))
    ax[1].set(title="Time-step refinement at bond 8",xlabel="fixed step",ylabel="through time 8")
    fig.savefig(Path(__file__).with_name("figures")/"rational_ring.png",dpi=160);plt.close(fig)


if __name__=="__main__":main()
