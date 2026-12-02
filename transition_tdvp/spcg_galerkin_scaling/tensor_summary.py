"""Offline table including censored runs. Re-audit earlier uniformization measurements."""
import csv
import gzip
import json
from pathlib import Path
import shlex
from .tensor_channel import generator_channel_defect,enlarge_legacy_bracket


def summarize():
    folder=Path(__file__).with_name("results")
    rows=[]; scores=[]
    for path in sorted((folder/"tensor").glob("*.jsonl.gz")):
        with gzip.open(path,"rt") as f:meta,*events=map(json.loads,f)
        cfg=meta["options"]
        samples=[e for e in events if e.get("metrics") is not None]
        for e in samples:
            m=e["metrics"]
            if meta["model"]=="swssb" and "reference_channel_defect" not in m:
                delta=generator_channel_defect(meta["n"],meta["alpha"])
                enlarge_legacy_bracket(meta["n"],e["time"],meta["alpha"],m,delta)
            if meta["model"]=="swssb" and "empirical_cp_roundoff_allowance" not in m:
                if m["numerical_root_lower"]<=0:raise ValueError("historical positivity is uncertified")
                m.update(cp_lower=max(0.,m["cp_lower"]-1e-11),cp_upper=m["cp_upper"]+1e-11,
                         empirical_cp_roundoff_allowance=1e-11,negative_part_upper=0.,
                         positivity="on-support PSD lower bound")
            scores.append(dict(case=path.name,time=e["time"],**{k:m.get(k) for k in
                ("cp_lower","cp_upper","cp_exact_populations","reference_frobenius_bound","reference_channel_defect","density_distance","positivity","negative_part_upper","empirical_cp_roundoff_allowance")}))
        paths=[p for e in events for p in e.get("paths",[])]
        stages=[s for p in paths for s in p.get("stages",[])]
        solves=[i for s in stages for i in s["solves"]]
        fits=[p["witness"] for p in paths if "witness" in p]
        obs=samples[-1]["metrics"]
        exacts=[e["metrics"]["cp_exact_populations"] for e in samples if "cp_exact_populations" in e["metrics"]]
        native=sorted(set(s["linear_method"] for s in solves))
        accepted=[e for e in events if e["kind"]=="accepted"]
        committed=[p for e in accepted for p in (e["paths"][1:] if len(e["paths"])==3 else e["paths"])]
        legacy=meta.get("legacy_guard","_rtol" not in path.name)
        postmask=meta["model"]=="fermion" and meta["arm"]=="S-II-P" and "_occupied" not in path.name
        grid=meta["time_grid"]
        cmd=["python3","-m","transition_tdvp.spcg_galerkin_scaling.tensor_runs","--model",meta["model"],"--n",str(meta["n"]),
             "--arm",meta["arm"],"--step",f"{grid[1]-grid[0]:.14g}","--steps",str(len(grid)-1),"--chi",str(cfg["chi"]),
             "--chi-h",str(cfg["chi_h"]),"--work",str(cfg["work"]),"--maxiter",str(cfg["maxiter"]),"--force-tol",str(cfg["force_tol"])]
        if meta["model"]=="swssb":cmd+=["--alpha",str(meta["alpha"])]
        else:cmd+=["--seed-time",str(grid[0])]
        if not cfg["adaptive"]:cmd+=["--fixed"]
        if legacy:cmd+=["--legacy-guard"]
        if meta.get("refresh_seed"):cmd+=["--refresh-seed"]
        if cfg.get("max_attempts",1000)!=1000:cmd+=["--max-attempts",str(cfg["max_attempts"])]
        if meta.get("reference_bond",12)!=12:cmd+=["--reference-bond",str(meta["reference_bond"])]
        if cfg["local_tol"]!=1e-4:cmd+=["--local-tol",str(cfg["local_tol"])]
        if postmask:cmd+=["--postmask-dark"]
        if cfg.get("witness_solver","davidson")!="davidson":cmd+=["--witness",cfg["witness_solver"]]
        rows.append(dict(case=path.name,command="env VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "+shlex.join(cmd),
                         base_revision="48b9ca200883e5cb284f910e9c44ef4bbfbbdd54",model=meta["model"],n=meta["n"],arm=meta["arm"],alpha=meta["alpha"],
                         guard=("centered_bound_only" if legacy else "with_suffix_interval") if meta["model"]=="swssb" else ("refreshed_whitening" if meta.get("refresh_seed") else "fixed_seed_whitening"),
                         chi=cfg["chi"],chi_H=cfg["chi_h"],work=cfg["work"],force_tol=cfg["force_tol"],local_tol=cfg["local_tol"],
                         adaptive=cfg["adaptive"],witness_solver=cfg.get("witness_solver","davidson"),
                         dense_startup=meta["dense_startup"],support=meta["support"],reference=meta["reference"],
                         start=meta["time_grid"][0],target=meta["time_grid"][-1],attained=samples[-1]["time"],
                         completed=meta["completed"],failure=events[-1].get("reason",""),
                         accepted=len(accepted),rejected=sum(e["kind"]=="rejected" for e in events),
                         end_lower=obs["cp_lower"],end_upper=obs["cp_upper"],end_population=obs.get("cp_exact_populations"),
                         path_lower=max(e["metrics"]["cp_lower"] for e in samples),path_upper=max(e["metrics"]["cp_upper"] for e in samples),
                         path_population=max(exacts,default=None),force_backends=";".join(native),force_iterations=sum(s["iterations"] for s in solves),
                         max_stage_residual=max([s.get("projected_residual_abs",s.get("full_residual_abs",0.)) for s in solves],default=None),
                         peak_force_bond=max((s.get("peak_measured_bond",0) for s in solves),default=0),
                         peak_root_bond=max(e["x_bond"] for e in events),peak_witness_bond=max(e["h_bond"] for e in events),
                         repair_attempt_count=sum(f["repair"] for f in fits),restart_attempt_count=sum(f["restart"] for f in fits),
                         repairs_on_committed_paths=sum(p["witness"]["repair"] for p in committed),
                         restarts_on_committed_paths=sum(p["witness"]["restart"] for p in committed),
                         max_accepted_w=max((e["paths"][-1]["witness"]["w"] for e in accepted),default=None),
                         max_root_support=max((s["root_support"] for s in stages),default=None),
                         numerical_s=meta["numerical_seconds"],scoring_s=meta["scoring_seconds"]))
    for name,out in [("tensor_summary",rows),("tensor_observations",scores)]:
        with (folder/(name+".csv")).open("w") as file:
            writer=csv.DictWriter(file,fieldnames=list(out[0]),lineterminator="\n")
            writer.writeheader();writer.writerows(out)
    oracle=[s for s in scores if s["cp_exact_populations"] is not None]
    excess=max([0.]+[max(s["cp_lower"]-s["cp_exact_populations"],s["cp_exact_populations"]-s["cp_upper"]) for s in oracle])
    validation=dict(cases=len(rows),completed=sum(r["completed"] for r in rows),
                    censored=sum(not r["completed"] for r in rows),accepted_or_initial_observations=len(scores),
                    independent_population_comparisons=len(oracle),maximum_oracle_interval_excess=excess,
                    intervals_consistent_at_1e_12=excess<=1e-12)
    (folder/"tensor_validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    if excess>1e-12:
        raise ArithmeticError("the interval validation failed against an independent population score")
    return rows


if __name__=="__main__":
    summarize()
