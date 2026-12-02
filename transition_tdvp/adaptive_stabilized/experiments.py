"""Matched root-only stress tests. The scorer is separate from the time integrator."""
import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import matrix
from ..benchmarks import get_model
from ..swssb_relaxation import UniformOddStart
from ..exact_solver_comparison.diagnostics import Scorer
from ..exact_solver_comparison.trajectory import Case

OUT = Path(__file__).with_name("results")
LOGS = OUT / "root_trials"


@dataclass(frozen=True)
class Experiment:
    name: str
    model: str
    n: int
    chi: int
    alpha: float = 0.
    options: dict = field(default_factory=dict)
    steps: int = 48
    stop: float = .5

    def times(self):
        if self.model == "swssb" or self.model=="auxiliary_spin":
            return np.linspace(0., self.stop, self.steps + 1)
        return np.r_[0., np.geomspace(.001,self.stop,self.steps+1)]

    def model_instance(self):
        if self.model=="swssb":
            return UniformOddStart(self.n,self.alpha)
        return get_model(self.model, self.n, self.alpha)


def historical_case(model,arm):
    if model=="swssb":
        return Case(model,arm,6,4,40,8.,alpha=.44)
    return Case(model,arm,4,16,48,.5,start=.001)


def design():
    sw=Experiment("sw_pcg","swssb",6,4,.44,steps=40,stop=8.)
    spin=Experiment("s120_pcg","s120",4,16)
    ferm=replace(spin,name="fermion_pcg",model="fermion")
    yield from (sw,spin,ferm)
    for base in (sw,spin,ferm):
        for suffix, backend in (("dav","davidson"),("exact","exact")):
            yield replace(base,name=base.model+"_"+suffix,options={"backend":backend})
    for base in (spin,ferm):
        for suffix,backend in (("gal","galerkin"),("eg","exact_projected")):
            yield replace(base,name=base.model+"_"+suffix,options={"backend":backend})
    # Match structural ablations at one fixed bond. An inactive fit is observational.
    for suffix,opts in {
        "no_force_mask":{"restrict_force":False}, "odd_diagonal":{"support":"odd_diagonal"},
        "fixed":{"adaptive":False}, "no_repair":{"active":False},
        "higher_hbond":{"chi_h":8}, "adaptive_bond":{"chi_max":8},
        "time_only":{"adaptive":True,"force_check":False,"active":False,"support":"none"},
        "active_only":{"adaptive":False,"force_check":False,"active":True,"support":"none"},
        "support_only":{"adaptive":False,"force_check":False,"active":False},
        "force_only":{"adaptive":False,"force_check":True,"active":False,"support":"none"},
        "all_off":{"adaptive":False,"force_check":False,"active":False,"support":"none"},
    }.items():
        yield replace(sw,name="sw_"+suffix,options=opts)
    for label, change in (("unrestricted",{}),("support",{"support":"odd"}),
                          ("feedback",{"active":True}),("time",{"adaptive":True})):
        opts=dict(backend="davidson",retraction="hermitian",adaptive=False,active=False,
                  force_check=False,support="none")
        yield replace(sw,name="sw_dav_"+label,options={**opts,**change})
    for label, change in (("raw",{}),("tighten",{"force_check":True}),
                          ("feedback",{"active":True}),("time",{"adaptive":True}),
                          ("combined",{"force_check":True,"active":True,"adaptive":True})):
        opts=dict(backend="galerkin",retraction="hermitian",adaptive=False,active=False,
                  force_check=False,common_radial=False)
        yield replace(spin,name="s120_ii_"+label,options={**opts,**change})
    yield replace(sw,name="sw_active_phase",alpha=.80)
    for rate in (.40,.48):
        yield replace(sw,name="sw_holdout_"+str(rate),alpha=rate)
    for steps in (40,80,160,320):
        yield replace(sw,name=f"sw_chi8_fixed_{steps}",chi=8,steps=steps,
                      options={"adaptive":False,"h0":8./steps})
    yield replace(sw,name="sw_chi8",chi=8)
    for rate in (.40,.48):
        yield replace(sw,name="sw_holdout_norestart_"+str(rate),alpha=rate,options={"restart":False})
    yield replace(spin,name="s120_ii_norestart",options=dict(backend="galerkin",retraction="hermitian",
                  force_check=False,adaptive=False,common_radial=False,restart=False))
    yield replace(spin,name="s120_ii_legacy_guard",options=dict(backend="galerkin",retraction="hermitian",
                  force_check=False,adaptive=False,common_radial=False,policy="legacy",restart=False))
    yield replace(sw,name="sw_dav_legacy_guard",options=dict(backend="davidson",retraction="hermitian",
                  force_check=False,adaptive=False,support="none",policy="legacy",restart=False))
    for model,base in (("s120",spin),("fermion",ferm)):
        yield replace(base,name=model+"_fixed",options={"adaptive":False})
        yield replace(base,name=model+"_loose",options={"atol":1e-3})
        yield replace(base,name=model+"_tight",options={"atol":1e-5})
    yield replace(spin,name="s120_gal_dense_fallback",options={"backend":"galerkin","projected_exact_fallback":True})
    yield replace(spin,name="s120_gal_budget2400",options={"backend":"galerkin","maxiter":240,"tight_maxiter":2400})
    yield replace(ferm,name="fermion_adaptive_opening",options={"seed_time":0.})
    yield replace(ferm,name="fermion_unmasked",options={"support":"none"})
    for backend in ("pcg","exact","galerkin","exact_projected"):
        yield replace(ferm,name="fermion_c2_"+backend,chi=2,options={"support":"none","backend":backend})
    yield replace(ferm,name="fermion_dark_c2",chi=2)
    yield replace(ferm,name="fermion_n5",n=5,chi=16,steps=12,stop=.04)
    yield replace(spin,name="s120_n5",n=5,chi=16,steps=12,stop=.04)
    yield replace(ferm,name="native_three_cells",model="auxiliary_spin",n=6,chi=64,steps=8,stop=.04)


def jsonable(obj):
    if isinstance(obj, dict):
        return {k:jsonable(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):
        return [jsonable(v) for v in obj]
    if isinstance(obj,np.generic):
        return jsonable(obj.item())
    if isinstance(obj,float) and not np.isfinite(obj):
        return None
    return obj


def record_case(spec):
    from .controller import Config,evolve
    options=dict(chi_x=spec.chi,chi_h=spec.chi,atol=1e-4,h0=.2,backend="pcg",active=True,
                 adaptive=True,force_check=True,restrict_force=True,retraction="polar",support={
                     "swssb":"odd","s120":"none","fermion":"dark","auxiliary_spin":"none"}[spec.model])
    if spec.model in ("s120","fermion"):
        options["seed_time"]=.001
    options.update(spec.options)
    cfg=Config(**options)
    model=spec.model_instance()
    scoring_model=spec.model_instance()
    scorers={}
    times=spec.times()
    meta=dict(kind="parameters",case=asdict(spec),config=asdict(cfg),observation_times=times.tolist())
    dest=LOGS / (spec.name+".jsonl.gz")
    tmp=dest.with_suffix(".partial")
    started=perf_counter()
    with gzip.open(tmp,"wt",compresslevel=6) as log:
        def save(row):
            log.write(json.dumps(jsonable(row),allow_nan=False,separators=(",",":"))+"\n")
        save(meta)
        for r,state in evolve(model,times,cfg):
            r=dict(r)
            raw=r.pop("_raw_before_repair",None)
            if r["kind"] in ("initial","accepted"):
                if state.chi_x not in scorers:
                    scorers[state.chi_x]=Scorer(scoring_model,state.chi_x)
                score=scorers[state.chi_x]
                x=matrix(state.x)
                h=None if state.h is None else matrix(state.h)
                r["metrics"]=score.score(state.time,x,h)
                if raw is not None:
                    r["cp_before_repair"]=float(np.linalg.norm(raw-score.reference(state.time)[1]))
                r["actual_root_bond"]=state.x.bond_dimension()
                r["actual_witness_bond"]=state.h.bond_dimension() if state.h is not None else None
            save(r)
            log.flush()
        save(dict(kind="resource",elapsed_seconds=perf_counter()-started))
    tmp.replace(dest)
    return spec.name


def load_case(spec):
    with gzip.open(LOGS/(spec.name+".jsonl.gz"),"rt") as f:
        return [json.loads(line) for line in f]


def summarize(spec):
    data=load_case(spec)
    kept=[r for r in data if "metrics" in r]
    sampled=[r for r in kept if r.get("observation",False)]
    last=kept[-1]
    t=last["time"]
    target=spec.stop
    failed=next((r for r in data if r["kind"]=="failed"),None)
    choices=[r for r in data if r["kind"] in ("accepted","rejected")]
    result=dict(name=spec.name,model=spec.model,n=spec.n,alpha=spec.alpha,chi_initial=spec.chi,
                requested_time=target,attained_time=t,status="complete" if t==target and not failed else "failed",
                accepted=len(kept)-1,rejected=sum(r["kind"]=="rejected" for r in data),
                observed=len(sampled),requested_observations=len(spec.times()),
                max_observed_cp=max((r["metrics"]["cp_error"] for r in sampled),default=None),
                max_accepted_cp=max(r["metrics"]["cp_error"] for r in kept),
                terminal_chi=last["actual_root_bond"],terminal_chi_h=last["actual_witness_bond"],
                failure_reason=",".join(failed["reasons"]) if failed else None,
                seconds=data[-1]["elapsed_seconds"])
    selected=[p for r in choices if r["kind"]=="accepted" for p in
              (r["paths"][1:] if len(r["paths"])==3 else r["paths"])]
    all_paths=[p for r in choices for p in r["paths"]]
    forces=[stage["force"] for path in all_paths for stage in path["stages"]]
    widths=[r["width"] for r in choices if r["kind"]=="accepted"]
    fits=[p["witness"] for p in selected if "witness" in p]
    result.update(applied_repairs=sum(p["repair"] for p in selected),
                  applied_openings=sum(p["opening"] for p in selected),
                  selected_factor_restarts=sum(w.get("restart_accepted",False) for w in fits),
                  attempted_force_stages=len(forces),
                  initial_solver_flags=sum(f["solves"][0]["status"]!="converged" for f in forces),
                  final_solver_flags=sum(f["solves"][-1]["status"]!="converged" for f in forces),
                  dense_projected_fallbacks=sum(f.get("dense_projected_fallback",False) for f in forces),
                  tightened_stages=sum(f["tightened"] for f in forces),
                  unresolved_stages=sum(not f["reliable"] for f in forces),
                  mismatch_trials=sum(r.get("comparison",{}).get("event_mismatch",False) for r in choices),
                  accumulated_local_estimate=last.get("local_error_sum",0.),
                  min_accepted_width=min(widths,default=None),max_accepted_width=max(widths,default=None))
    result.update({k:v for k,v in last["metrics"].items() if not isinstance(v,(dict,list))})
    result["final_cp"]=result["cp_error"] if result["status"]=="complete" else None
    return result


def write_summary():
    rows=[summarize(s) for s in design() if (LOGS/(s.name+".jsonl.gz")).exists()]
    if not rows: return
    with (OUT/"root_endpoints.csv").open("w") as f:
        writer=csv.DictWriter(f,dict.fromkeys(k for r in rows for k in r),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names",nargs="*",help="Case names, default all")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--summary-only",action="store_true")
    parser.add_argument("--redo",action="store_true")
    args=parser.parse_args()
    LOGS.mkdir(parents=True,exist_ok=True)
    requests=set(args.names)
    exp=list(design())
    if requests-set(e.name for e in exp):
        parser.error("unknown case name")
    if not args.summary_only:
        jobs=[c for c in exp if (not requests or c.name in requests)
              and (args.redo or not (LOGS/(c.name+".jsonl.gz")).exists())]
        with ProcessPoolExecutor(args.workers) as pool:
            for name in pool.map(record_case,jobs):
                print(name,flush=True)
    write_summary()
