"""Render selected rows without hiding failed trials. All raw outcomes remain in the CSVs."""
from pathlib import Path
import numpy as np
import pandas as pd
from .ring_analysis import R


def fmt(v):
    if pd.isna(v):return "—"
    if isinstance(v,(int,np.integer)):return str(v)
    if isinstance(v,(float,np.floating)):return f"{v:.5g}"
    return str(v)


def grid(cols,values):
    return "\n".join(["| "+" | ".join(cols)+" |","|"+"|".join("---" for _ in cols)+"|"]+["| "+" | ".join(fmt(v) for v in row)+" |" for row in values])


def main():
    cases=pd.read_csv(R/"ring_cases.csv");obs=pd.read_csv(R/"ring_observations.csv")
    bonds=pd.read_csv(R/"ring_thresholds.csv");frozen=pd.read_csv(R/"ring_frozen.csv")
    checks=pd.read_csv(R/"ring_certificate_checks.csv")
    parts=["# Ring numerical tables",
        f"The archive contains {len(cases)} runs including {sum(cases.status=='completed')} completions, with {int(cases.new_force_evaluations.sum())} numerical force evaluations after counting shared continuation prefixes once. Timings measure the concurrent machine and include setup. Bounds use the arithmetic conditions in the main report. Blank entries have no available measurement.",
        "## T=8 at the transition reference rate",
        "The following values are the smallest actually tested caps within the product-metric, charge-resolved midpoint runs. The refined column requires independently scored passing runs at two time steps, with change at most one fifth of the target. Force and work caps are recorded for each pair in the CSV. The necessary single-cut rank comes from an independent exact finite-ring reference. The reference-only entries extend beyond dynamic validation."]
    z=bonds.query("alpha==.44 and t==8 and epsilon==.001 and metric=='endpoint'").sort_values(["n","arm"])
    from ..spcg_galerkin_scaling.ring_reference import split_refs
    from .ring_analysis import refs
    rows=[]
    for n in (6,8,10,12,14,16,18,20):
        v=refs(n,.44,"uniform").get(8.)
        floor=max(next(k for k in range(1,len(x["s"])+1) if np.linalg.norm(x["s"][k:])<=.001) for x in v["schmidt"])
        vals=[]
        for arm in ("A","G"):
            b=z[(z.n==n)&(z.arm==arm)]
            vals.extend([b.iloc[0][col] if len(b) else None for col in ("smallest_observed","smallest_time_refined")])
        rows.append([n,floor,*vals])
    parts.append(grid(["Sites","Necessary rank","Ambient observed","Ambient refined","Galerkin observed","Galerkin refined"],rows))
    parts.extend(["## Finite-bond trajectories",
        "The final column is the maximum error over common observation times through the time reached. The terminal signed error refers to the last accepted root, even if the run stopped before its requested horizon."])
    z=cases.query("prep=='uniform' and mesh=='new' and metric=='product' and adaptive=='fixed' and guard=='residual' and alpha==.44 and T==8")
    z=z[((z.n.isin([6,8]))&(z.h==.2))|((z.n>=10)&(z.chi>2)&(z.h==.1)&((z.work>=64)|(z.n==10)))|
        ((z.n>=16)&(z.chi==2))]
    rows=[[r.n,r.chi,r.work,r.arm,r.status,r.attained,r.achieved_endpoint,r.peak_observations,r.reason] for _,r in z.sort_values(["n","chi","arm","status"]).iterrows()]
    parts.append(grid(["Sites","Root cap","Initial work cap","Arm","Status","Time reached","Terminal signed error","Peak sampled","Reason"],rows))
    parts+=["## Near-stationarity and local preparations","Horizons for stationary runs were chosen offline. The table records both the requested time and the attained time. Local perturbations include their initial cap error."]
    z=cases.query("T>=16 or prep=='local'").sort_values(["n","prep","alpha","arm"])
    rows=[]
    for _,r in z.iterrows():
        s=obs[(obs.name==r["name"])&(np.abs(obs.t-r["attained"])<1e-7)];dist=s.ref_stationary_l1.iloc[0] if len(s) else None
        rows.append([r.n,r.alpha,r.prep,r.arm,r["T"],r.attained,r.initial_cp,r.achieved_endpoint,dist,r.reason])
    parts.append(grid(["Sites","Rate","Prep","Arm","Target time","Attained","Initial root error","Terminal signed error","True stationary distance at sample","Stop reason"],rows))
    parts+=["## Strict cumulative target","The numerical controller uses no time-doubling trial here. The CP bound applies at the attained time. The path certificate and original force and stored-sign checks were gates in every accepted step."]
    z=cases[cases.adaptive.str.startswith("strict")].sort_values(["n","chi","adaptive","arm"])
    parts.append(grid(["Sites","Bond","Rate","Arm","Target","Horizon","Attained","CP upper","Signed error","Rejects","Status"],
        [[r.n,r.chi,r.alpha,r.arm,r.adaptive[6:],r["T"],r.attained,r.final_cp_certificate,r.achieved_endpoint,r.rejected_steps,r.status] for _,r in z.iterrows()]))
    parts+=["## Frozen intrinsic projection-order coupling","At a common *numerical* root, an independently assembled finite odd-space force and restricted matrix determine the exact projected and ambient velocities. The table gives maxima over available common snapshots for each stratum. The intrinsic column is the norm of the post-radial velocity difference. Achieved solver error is the largest native-to-direct absolute velocity discrepancy in either arm at the stated tolerance. The largest observed projected-K condition number, weighted by no statistical model, is a finite-chain diagnostic."]
    z=frozen[frozen.chi==4].copy()
    z["error"]=z[["G_1e-07_delta","A_1e-07_delta"]].max(axis=1)
    zz=z.groupby(["n","alpha"]).agg({"difference":"max","coupling":"max","condition_K":"max","error":"max"}).reset_index()
    parts.append(grid(["Sites","Rate","Intrinsic velocity gap","Coupling norm","Condition number","Native error at 1e-7"],zz.values.tolist()))
    both=checks.dropna(subset=["actual","cp_upper","density_actual","density_upper"])
    if len(both):
        signed=(both.actual-both.cp_upper);den=both.density_actual-both.density_upper
        parts.append(f"Across {len(both)} matched stored roots, the maximum measured excess over the floating-point signed-root and density certificates was {signed.max():.3g} and {den.max():.3g}, respectively. Overlaps and repeated time-zero checkpoints are included. These comparisons test the estimates against an independently propagated finite-ring reference.")
    parts.append("Full trajectories, attempts, separate cost accounting and refinement source names can be recovered from the [case table](results/ring_cases.csv), [threshold table](results/ring_thresholds.csv) and [manifest](results/ring_manifest.jsonl).")
    (R.parent/"ring_tables.md").write_text("\n\n".join(parts)+"\n")


if __name__=="__main__":main()
