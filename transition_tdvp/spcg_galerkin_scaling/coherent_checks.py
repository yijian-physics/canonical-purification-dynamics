"""Observer-only comparisons of global MPO overlap, one-step resets and within-support perturbations."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import expm

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from ..adaptive_stabilized.controller import Checkpoint, Structure, _interval
from ..adaptive_stabilized.experiments import jsonable
from ..evolution import psd_root
from ..exact_solver_comparison.diagnostics import Scorer
from .coherent_reference import gaussian_root_mpo,gaussian_root_error,spin_density_mpo
from .general import Case,OUT,LOG,load_case
from .stage import stage_provider


def resets():
    rng=np.random.default_rng(1931)
    with (OUT/"coherent_resets.jsonl").open("w") as out:
        for model in ("s120","fermion"):
            for cap in (2,4,16):
                base=Case(model,4,cap,"S-PCG")
                phys=base.model_instance()
                score=Scorer(phys,cap)
                st=Structure(4,"none")
                physical=Structure(4,"dark").projector if model=="fermion" else np.eye(16)
                random=rng.normal(size=(16,16))+1j*rng.normal(size=(16,16))
                random=physical@(random+random.conj().T)@physical
                random/=np.linalg.norm(random,2)
                for t,dt in ((.04,.023),(.25,.10)):
                    ref=score.reference(t)[1]
                    u=expm(1j*1e-4*random)
                    for arm in ("S-PCG","S-II-P","E-A","E-II"):
                        case=Case(model,4,cap,arm)
                        cfg=case.config()
                        saved=None
                        for delta,root in ((0.,ref),(1e-4,u@ref@u.conj().T)):
                            x=st.store(root,cap,True)
                            num=matrix(x)
                            s,V=np.linalg.eigh(num)
                            factor=st.store((V*np.sqrt(s.clip(0)))@V.conj().T,cap)
                            cp=Checkpoint(t,x,factor,cap,cap)
                            nxt,trail,_=_interval(phys,cp,dt,cfg,st,cfg.atol,stage_force=stage_provider(arm))
                            end=matrix(nxt.x)
                            vref=score.reference(t+dt)[1]
                            row=dict(spec=asdict(case),t=t,dt=dt,delta=delta,
                                 pretrunc_perturbation=np.linalg.norm(root-ref),pretrunc_forbidden=np.linalg.norm((np.eye(16)-physical)@root),
                                 reset_defect=np.linalg.norm(num-ref),postcut_dark_defect=np.linalg.norm((np.eye(16)-physical)@num),
                                 accepted=not trail["reasons"],reasons=trail["reasons"],opened=trail["opening"],
                                 endpoint_error=np.linalg.norm(end-vref) if not trail["reasons"] else None)
                            if saved and not trail["reasons"] and saved[2]:
                                dx=np.linalg.norm(saved[0]-num);dy=np.linalg.norm(saved[1]-end)
                                row.update(input_difference=dx,output_difference=dy,amplification=dy/dx if dx>1e-13 else None)
                            else:saved=(num,end,not trail["reasons"])
                            file=LOG/(case.name+".jsonl.gz")
                            if file.exists():
                                hits=[r["metrics"]["cp_error"] for r in load_case(file) if "metrics" in r and abs(r["time"]-t-dt)<1e-12]
                                row["ordinary_endpoint"]=hits[0] if hits else None
                            out.write(json.dumps(jsonable(row),allow_nan=False)+"\n")


def overlaps():
    with (OUT/"coherent_overlap.jsonl").open("w") as out:
        for f in sorted((OUT/"frozen_inputs").glob("fermion*.npz")):
            with np.load(f) as v:
                n=int(v["n"]);t=float(v["time"])
                if t not in (.04,.5):continue
                x=tn.MPS(n)
                x.tensors=[v["x"+str(i)] for i in range(n)]
                model=Case("fermion",n,int(v["cap"]),str(v["arm"])).model_instance()
                exact=float(np.linalg.norm(matrix(x)-model.reference_root(t)))
                a=gaussian_root_error(x,n,t,64)
                row=dict(input=f.name,exact_error=exact,**a)
                out.write(json.dumps(row)+"\n")
    # A candidate made independently at a smaller cap tests the global reference
    # bracket; these are convergence experiments on reference preparations only.
    with (OUT/"gaussian_reference_resources.jsonl").open("w") as out:
        for n in (8,12,16,24,32):
            for t in (.04,.5):
                start=perf_counter()
                x,tail=gaussian_root_mpo(n,t,8)
                for cap in (16,32):
                    a=gaussian_root_error(x,n,t,cap)
                    out.write(json.dumps(dict(n=n,time=t,candidate_cap=8,candidate_discard_bound=tail,
                         observer_cap=cap,elapsed_cumulative=perf_counter()-start,**a))+"\n")
                    out.flush()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("resets","overlaps"))
    args=p.parse_args()
    (resets if args.task=="resets" else overlaps)()
