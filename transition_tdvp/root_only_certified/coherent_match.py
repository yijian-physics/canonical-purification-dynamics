"""Reproduce the original adaptive accepted physical half-step grid with no witness."""
import csv,json,gzip
from factor_tdvp.tangent_solver import tn
from time import perf_counter
from pathlib import Path
from .coherent_native import Config,evolve,OUT,observer
from .certificate import CertificateState,native_interval
from ..coherent import make_fermion,make_s120
from ..spcg_galerkin_scaling import tensor_runs

def main():
    old=json.loads((OUT.parent/"coherent_replay.json").read_text())
    out=[]
    for entry in old:
        with gzip.open(Path(tensor_runs.__file__).with_name("results")/"tensor"/entry["record"],"rt") as f:
            meta,*records=map(json.loads,f)
        base=[r for r in records if "metrics" in r]
        accepted=[r for r in records if r["kind"]=="accepted"]
        grid=[z for r in accepted for z in (r["start"]+r["width"]/2,r["time"])]
        model=(make_fermion if entry["model"]=="fermion" else make_s120)(4)
        for prep in ("dense","native"):
            cfg=Config(model=entry["model"],arm=entry["arm"],preparation=prep,stop=grid[-1],
                       maxiter=meta["options"]["maxiter"],force_tol=meta["options"]["force_tol"])
            start=perf_counter();raw=list(evolve(cfg,observation_times=grid));secs=perf_counter()-start
            states=[(q,x) for q,x in raw if x is not None]
            by_t={q["t"]:x for q,x in states}
            scores=[observer(model,by_t[r["time"]],r["time"])["cp_high"] for r in base if r["time"] in by_t]
            actual=[r["metrics"]["cp_upper"] for r in base]
            ledger=CertificateState()
            for (a,x),(b,y) in zip(states,states[1:]):
                h=b["t"]-a["t"]
                local=native_interval(x,y,h,model,work=16)["density_bound"]
                local=min(local,b.get("opening",{}).get("seed_density_bound",float("inf")))
                ledger=ledger.propose(b["t"],local,negative=b["negative"],root_lower=None if model.fermion else b["lower"],root_norm_upper=tn.norm(y))
            out.append(dict(model=cfg.model,arm=cfg.arm,preparation=prep,completed=states[-1][0]["t"]==cfg.stop,
                            attained=states[-1][0]["t"],stop_reason=raw[-1][0].get("reason",""),inner_target=cfg.force_tol,
                            budget=cfg.maxiter,common_points=len(scores),original_points=len(actual),postseed_half_steps=len(states)-2,
                            last_score=scores[-1] if scores else None,original_last_score=actual[-1],
                            peak_score=max(scores,default=None),original_peak=max(actual),endpoint_certificate=ledger.cp_bound,
                            numerical_s=secs,deposited_baseline_numerical_s=meta["numerical_seconds"],current_baseline_replay_s_including_score=entry["seconds"]))
    with (OUT.parent/"coherent_original_grid.csv").open("w") as f:
        w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)

if __name__=="__main__":main()
