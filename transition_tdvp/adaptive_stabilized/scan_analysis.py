"""Summarize declared observations, censored trajectories, representation and CMI tests."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import linregress, t as student_t

from .scan_reference import OUT, RATES, SIZES, TARGETS, TIMES, caps
from .scan_runs import design


def read_jsonl(path):
    with gzip.open(path,"rt") as f:
        return [json.loads(line) for line in f]


def write_table(file, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/file).open("w") as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cmi_fit(row):
    y=np.array([r["cmi"] for r in row["local"].values()])
    x=np.arange(len(y))
    result=dict(n=row["n"],alpha=row["alpha"],preparation=row["preparation"],time=row["time"],
                widths="0-"+str(len(y)-1),status="not_resolved")
    if len(y)<5 or min(y)<=1e-11 or any(np.diff(y)>=0) or y[0]/y[-1]<10:
        return result
    def regression(x,y):
        return linregress(x,np.log(y))
    fits=[regression(x,y),regression(x[1:],y[1:]),regression(x[:-1],y[:-1])]
    fit=fits[0]
    scales=[-1/f.slope for f in fits]
    if fit.rvalue**2<.97 or max(abs(s/scales[0]-1) for s in scales[1:])>.25:
        return result
    span=student_t.ppf(.975,len(y)-2)*fit.stderr
    if fit.slope+span>=0:
        return result
    return dict(**{**result,"status":"finite_window_decay"},length=scales[0],
                slope_ci_low=fit.slope-span,slope_ci_high=fit.slope+span,
                formal_length_ci_low=-1/(fit.slope-span),formal_length_ci_high=-1/(fit.slope+span),
                drop_first_length=scales[1],drop_last_length=scales[2],r_squared=fit.rvalue**2)


def summarize():
    refs={(r["n"],r["alpha"],r["preparation"],r["time"]):r for r in read_jsonl(OUT/"reference.jsonl.gz")}
    grid=design()
    manifest=[]
    rows=[]
    for c in grid:
        file=OUT/"runs"/c.filename
        if not file.exists():
            manifest.append(dict(file=c.filename,status="missing"))
            continue
        raw=read_jsonl(file)
        head=raw[0]
        obs=[z for z in raw if z["kind"]=="observe"]
        last=raw[-1]
        samples=[q["score"] for q in obs]
        trials=[q for q in raw if q["kind"]=="attempt"]
        accepted=[q for q in trials if q["accepted"]]
        manifest.append(dict(file=c.filename,status=head["status"],attained=head["attained"],
                             requested=c.times[-1],reason=last.get("reason","")))
        prep="local" if c.task=="local" else "uniform"
        ref=[refs[c.n,c.alpha,prep,z["time"]] for z in obs]
        bonds=[a["bonds"][str(c.chi)] for a in ref]
        end=last.get("score",{})
        r=dict(file=c.filename,n=c.n,alpha=c.alpha,chi=c.chi,task=c.task,held_out=head["held_out"],
               tol=c.tol,status=head["status"],requested=c.times[-1],attained=head["attained"],
               final_cp=end.get("cp") if head["status"]=="finished" else None,
               last_cp=end.get("cp"),peak_cp=max(s["cp"] for s in samples),
               final_abs=end.get("absolute"),final_density_l1=end.get("density_l1"),
               final_neg=end.get("negative"),final_even=end.get("even_weight"),
               end_floor=bonds[-1]["floor"] if head["status"]=="finished" else None,
               peak_floor=max(z["floor"] for z in bonds),
               end_tt=bonds[-1]["tt_normalized"] if head["status"]=="finished" else None,
               peak_tt=max(z["tt_normalized"] for z in bonds),
               observations=len(obs),accepted=len(accepted),rejected=len(trials)-len(accepted),
               h_min=min((z["h"] for z in accepted),default=None),
               h_max=max((z["h"] for z in accepted),default=None),
               sum_local=sum(z["estimate"] for z in accepted),
               max_null=max((p["null_source"] for z in trials for p in z["stages"]),default=0.),
               bridges=sum(p.get("opening",False) for z in accepted for p in z["stages"]),
               max_sign_residual=max(abs(s["sign_residual"]) for s in samples),
               max_trace_drift=max(abs(s["trace_drift"]) for s in samples),
               max_forbidden=max(s["even_weight"] for s in samples),
               seconds=head["elapsed_integration_seconds"])
        rows.append(r)
    write_table("manifest.csv",manifest)
    write_table("endpoints.csv",rows)
    thresholds=[]
    smallest=lambda c:min(c) if c else None
    for prep,times in (("uniform",TIMES),("local",(0.,.25,.5))):
        for n in SIZES:
            for a in RATES:
                if (n,a,prep,times[-1]) not in refs:
                    continue
                select=[r for r in rows if r["n"]==n and r["alpha"]==a and r["task"]==prep and r["tol"]==1e-4]
                if not select:continue
                tested=sorted(r["chi"] for r in select)
                for eps in TARGETS:
                    for which,tvec,field in [("end",times[-1:],"final_cp"),("path",times,"peak_cp")]:
                        states=[refs[n,a,prep,t]["bonds"] for t in tvec]
                        # Every integer rank can be checked directly against the cut spectra.
                        integer_floor=0
                        for t in tvec:
                            for cut in refs[n,a,prep,t]["cuts"]:
                                s=np.asarray(cut["schmidt"])
                                k=next(k for k in range(len(s)+1) if np.linalg.norm(s[k:])<=eps)
                                integer_floor=max(integer_floor,k)
                        necessary=smallest([k for k in caps(n) if max(s[str(k)]["floor"] for s in states)<=eps])
                        achievable=smallest([k for k in caps(n) if max(s[str(k)]["tt_normalized"] for s in states)<=eps])
                        passed=smallest([r["chi"] for r in select if r["status"]=="finished" and r[field]<=eps])
                        thresholds.append(dict(n=n,alpha=a,task=prep,epsilon=eps,metric=which,
                                               necessary_integer=integer_floor,necessary_representation_grid=necessary,achievable_representation_grid=achievable,
                                               successful_tested_grid=passed,
                                               censored="no_finished_pass" if passed is None else "",
                                               max_tested=max(tested),caps=" ".join(map(str,tested))))
    write_table("bonds.csv",thresholds)
    write_table("cmi_windows.csv",[cmi_fit(r) for r in refs.values()])
    return rows,thresholds,refs


def figures(rows, thresholds, refs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7.3),sharex=True,layout="constrained")
    for col,eps in enumerate(TARGETS):
        for row,method in enumerate(("end","path")):
            ax=axes[row,col]
            for n in SIZES:
                data=sorted((r for r in thresholds if r["task"]=="uniform" and r["metric"]==method
                             and r["epsilon"]==eps and r["n"]==n),key=lambda r:r["alpha"])
                vals=[r["successful_tested_grid"] if r["successful_tested_grid"] else np.nan for r in data]
                line,=ax.plot(RATES,vals,"o-",ms=3,label=f"N={n}")
                for r in data:
                    if not r["successful_tested_grid"]:
                        ax.plot(r["alpha"],r["max_tested"],"^",color=line.get_color(),mfc="none",ms=8)
            ax.axvline(.44,color=".6",ls=":",lw=1)
            ax.set_title(f"{'Endpoint' if row==0 else 'Observation path'}, error ≤ {eps:g}")
            ax.set_ylabel("Smallest successful tested bond")
            ax.set_ylim(0,(14,27,69)[col])
            if row:ax.set_xlabel("Scrambling rate α")
    axes[0,0].legend(fontsize=8)
    fig.savefig(OUT/"bond_thresholds.png",dpi=150);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(13,3.9),layout="constrained")
    for n in SIZES:
        select=sorted([r for r in rows if r["task"]=="uniform" and r["n"]==n and r["chi"]==4
                       and r["tol"]==1e-4],key=lambda z:z["alpha"])
        line,=axes[0].plot([r["alpha"] for r in select],[r["final_cp"] for r in select],"o-",ms=3,label=f"N={n}")
        axes[0].plot(RATES,[r["end_floor"] for r in select],":",color=line.get_color())
    axes[0].set(xlabel="Scrambling rate α",ylabel="Root error, bond 4",title="T=8 error (solid) and Schmidt floor");axes[0].legend(fontsize=8)
    for a in (.15,.40,.44,.48,.8):
        r=refs[12,a,"uniform",8.]
        full=r["full_exterior_cmi"]; local=r["local"]
        axes[1].plot(list(map(int,full)),list(full.values()),"o-",ms=3,label=f"α={a}")
        axes[2].semilogy(list(map(int,local)),[v["cmi"] for v in local.values()],"o-",ms=3,label=f"α={a}")
    for ax in axes[1:]:
        ax.set(xlabel="Buffer width",ylabel="CMI (nats)")
    axes[1].set_title("N=12, T=8, full exterior");axes[2].set_title("N=12, T=8, exterior traced")
    axes[2].legend(fontsize=8)
    fig.savefig(OUT/"representation_cmi.png",dpi=150);plt.close(fig)


if __name__=="__main__":
    figures(*summarize())
