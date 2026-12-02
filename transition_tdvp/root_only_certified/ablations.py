"""Run matched finite-chain simplifications with an observer isolated from the solver."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict,dataclass,replace
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
from time import perf_counter
import numpy as np

from factor_tdvp.tangent_solver import matrix
from ..adaptive_stabilized.experiments import jsonable
from ..spcg_galerkin_scaling.general import Case
from ..exact_solver_comparison.diagnostics import Scorer
from .controller import Policy,evolve,signed_receipt
from .certificate import dense_interval

OUT=Path(__file__).with_name("results")/"ablations"
ARMS=("S-PCG","S-II-P")


@dataclass(frozen=True)
class Trial:
    model:str
    n:int
    chi:int
    arm:str
    variant:str="baseline"
    T:float=.04
    alpha:float=.44
    mesh:str="fixed"
    count:int=16
    seed:float=.001
    strict:float=0.
    tol:float=1e-4
    held:bool=False
    @property
    def name(self):
        tag=hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()[:8]
        return f"{self.model}_N{self.n}_D{self.chi}_{self.arm}_{self.variant}_{tag}"
    def times(self):
        if self.model=="swssb":return np.linspace(0,self.T,self.count+1)
        return np.r_[0.,np.geomspace(self.seed,self.T,self.count+1)]
    def setup(self):
        s=Case(self.model,self.n,self.chi,self.arm,alpha=self.alpha,stop=self.T,seed=self.seed)
        cfg=s.config()
        if self.variant.startswith("dark_"):
            model,observer,cfg0,arm,p=replace(self,variant=self.variant[5:]).setup()
            return model,observer,replace(cfg0,support="dark"),arm,p
        w={"passive":"passive","lazy":"lazy","no_H":"none","telescope":"none","one_newton":"newton1","no_restart":"no_restart",
           "absolute_repair":"absolute","density_repair":"density","minimal":"none"}
        p=Policy(witness=w.get(self.variant,"full"),
            retraction=("hermitian" if self.variant in ("hermitian","absolute_repair","density_repair") else
                        "lazy_abs" if self.variant in ("lazy_abs","minimal","telescope") else "polar"),
            rank="invariant" if self.variant in ("safe_probe","minimal","telescope") else "probe",time_policy=self.mesh,
            target=self.strict,method="local_channel" if self.variant=="telescope" else "hermite",cap_max=16 if self.variant=="adaptive_bonds" else 0,
            factor_max=self.chi if self.variant=="growing_factor" else 0,
            max_attempts=180 if self.strict else 450)
        half=max(2,self.chi//4)
        cfg=replace(cfg,chi_h=half if self.variant in ("small_factor","growing_factor") else self.chi,
             bridge=self.variant!="bridge_off",seed_time=0 if self.model=="swssb" or self.variant=="bridge_off" else self.seed,
             atol=self.tol,h0=.2,h_max=.2)
        arm={"identity":"II-identity","jacobi":"II-J","lsmr":"S-II"}.get(self.variant,self.arm)
        return s.model_instance(),s.model_instance(),cfg,arm,p


def design(group):
    train=[("swssb",6,4,.44,.4),("fermion",4,16,.44,.04),("s120",4,16,.44,.04)]
    if group=="train":
        for var in ("baseline","passive","lazy","no_H","small_factor","growing_factor","one_newton","no_restart",
                    "hermitian","lazy_abs","safe_probe","absolute_repair","density_repair","minimal","identity","jacobi","lsmr"):
            for m,n,cap,rate,T in train:
                for arm in ARMS:
                    if var in ("identity","jacobi","lsmr") and arm!="S-II-P":continue
                    yield Trial(m,n,cap,arm,var,T,rate,count=8 if m=="swssb" else 16)
    elif group=="held":
        for m,n,cap,rate,t,seed in [("swssb",6,4,.42,.8,.001),("swssb",6,4,.46,.8,.001),
            ("fermion",4,4,.44,.1,.0005),("fermion",4,16,.44,.25,.0005),
            ("s120",4,4,.44,.1,.0005),("s120",4,8,.44,.25,.0005)]:
            for arm in ARMS:
                for var in ("baseline","lazy","minimal"):
                    for steps in (16,32):
                        yield Trial(m,n,cap,arm,var,t,rate,count=steps,seed=seed,held=True)
    elif group=="mesh":
        for m,n,cap,rate,t in train:
            for arm in ARMS:
                for mesh in ("fixed","doubling","embedded"):
                    for var in ("baseline","minimal"):
                        yield Trial(m,n,cap,arm,var,t,rate,mesh,8 if m=="swssb" else 16)
    elif group=="long":
        for m in ("s120","fermion"):
            for cap,t,mesh in ((16,2.,"doubling"),(2,.5,"fixed"),(4,.5,"doubling"),(8,.5,"fixed")):
                for arm in ARMS:
                    for var in ("baseline","minimal"):
                        yield Trial(m,4,cap,arm,var,t,mesh=mesh,count=24)
    elif group=="strict":
        for m,n,c,t in (("swssb",4,4,.04),("fermion",4,16,.008),("s120",4,16,.008)):
            for eps in (.01,.001,.0001):
                for arm in ARMS:
                    for var in ("baseline","minimal"):
                        yield Trial(m,n,c,arm,var,t,mesh="defect",count=5,strict=eps)
    elif group=="strict_extended":
        for m,n,c,t in (("swssb",6,4,.4),("s120",4,16,.1),("fermion",4,16,.1),("fermion",4,4,.04)):
            for arm in ARMS:
                for var in ("minimal","adaptive_bonds") if c==4 else ("minimal",):
                    yield Trial(m,n,c,arm,var,t,mesh="defect",count=8,strict=.01)
    elif group=="held_dark":
        for c,t in ((4,.1),(16,.25)):
            for arm in ARMS:
                for v in ("baseline","lazy","minimal"):
                    for steps in (16,32):yield Trial("fermion",4,c,arm,"dark_"+v,t,count=steps,seed=.0005,held=True)
    elif group=="telescope":
        for m,n,c,t in (("swssb",4,4,.04),("fermion",4,16,.008),("s120",4,16,.008),("fermion",4,16,.1),("s120",4,16,.1)):
            for arm in ARMS:
                for eps in (.01,.001,.0001):yield Trial(m,n,c,arm,"telescope",t,mesh="defect",count=5,strict=eps)
    elif group=="stress":
        for m in ("s120","fermion"):
            for arm in ARMS:
                yield Trial(m,4,16,arm,"bridge_off",.004,count=4)
    else:raise ValueError(group)


def run(spec,refresh=False):
    OUT.mkdir(exist_ok=True)
    final=OUT/(spec.name+".jsonl.gz")
    if final.exists() and not refresh:return spec.name,"cached"
    model,independent,cfg,arm,policy=spec.setup()
    scorer=Scorer(independent,spec.chi)
    cfgdata=asdict(cfg)
    temp=OUT/(spec.name+f".{os.getpid()}.partial")
    started=perf_counter();obs_seconds=cert_seconds=0.
    previous=None;acc={k:0. for k in ("density","root","hermite")};maxcp=0.;maxrho=0.
    peaknegative=peakleak=peakinternal=peakbound=0.
    with gzip.open(temp,"wt",compresslevel=4) as f:
        def write(obj):
            f.write(json.dumps(jsonable(obj),allow_nan=False,separators=(",",":"))+"\n");f.flush()
        write(dict(kind="parameters",spec=asdict(spec),config=cfgdata,policy=asdict(policy),times=spec.times().tolist()))
        for rec,state,segments in evolve(model,spec.times(),cfg,arm,policy):
            rec=dict(rec)
            if rec["kind"]=="initial":
                previous=state
                x=matrix(state.x)
                acc={m:float(np.linalg.svd(x@x-model.initial_density,compute_uv=False).sum()) for m in acc}
            if rec["kind"] in ("initial","accepted"):
                rows=[]
                for node in (segments or (state,)):
                    x=matrix(node.x)
                    clock=perf_counter()
                    if previous.time<node.time:
                        costs=dense_interval(matrix(previous.x),x,node.time-previous.time,model.rhs,methods=tuple(acc),product=False)
                        for m in acc:acc[m]+=costs["bounds"][m]["best"]
                    else:costs=None
                    # Each entire reconstruction is valid independently. The per-step
                    # minimum is accumulated separately to permit switching methods.
                    step_best=0. if costs is None else costs["density_bound"]
                    if previous.time==0 and costs is None:best=acc["hermite"]
                    best+=step_best
                    bound=signed_receipt(node,best).cp_bound if node.time>0 else min(2.,2*c_negative(x)+np.sqrt(best))
                    cert_seconds+=perf_counter()-clock
                    clock=perf_counter()
                    if scorer.chi!=node.chi_x:scorer=Scorer(independent,node.chi_x)
                    h=None if node.h is None else matrix(node.h)
                    met=scorer.score(node.time,x,h)
                    obs_seconds+=perf_counter()-clock
                    rows.append(dict(t=node.time,cp=met["cp_error"],abs_cp=met["abs_error"],rho1=met["density_trace_error"],
                        rho2=met["density_fro_error"],negative=met["negative_norm"],witness=met["witness_distance"],
                        leakage=met.get("dark_root_defect",met.get("odd_support_defect",0.)),floor=met["chi_error_floor"],
                        cmi_error=met["cmi_error_max"],real_X=node.x.bond_dimension(),real_H=node.h.bond_dimension() if node.h else 0,
                        increments=costs["bounds"] if costs is not None else None,acc=dict(acc),best_density=best,cp_bound=bound))
                    previous=node
                    peakinternal=max(peakinternal,met["cp_error"]);peaknegative=max(peaknegative,met["negative_norm"])
                    peakleak=max(peakleak,rows[-1]["leakage"]);peakbound=max(peakbound,bound)
                rec["scores"]=rows
                if rec["observation"]:maxcp=max(maxcp,rows[-1]["cp"]);maxrho=max(maxrho,rows[-1]["rho1"])
            write(rec)
        status="completed" if abs(state.time-spec.T)<1e-13 else "censored"
        write(dict(kind="summary",status=status,attained=state.time,requested=spec.T,peak_observed_cp=maxcp,peak_observed_density=maxrho,
                   peak_internal_cp=peakinternal,peak_negative=peaknegative,peak_leakage=peakleak,
                   peak_bound=peakbound,seconds=perf_counter()-started,observer_seconds=obs_seconds,offline_certificate_seconds=cert_seconds,
                   process_highwater_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
    temp.replace(final)
    return spec.name,status


def c_negative(x):return float(np.linalg.norm(np.minimum(np.linalg.eigvalsh(x),0)))


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("groups",nargs="*")
    p.add_argument("--case",help="JSON Trial constructor dictionary")
    p.add_argument("--refresh",action="store_true");p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    items=[Trial(**json.loads(args.case))] if args.case else list(dict.fromkeys(c for g in args.groups for c in design(g)))
    if not items:p.error("select at least one group or a case")
    with ProcessPoolExecutor(args.workers) as pool:
        for future in as_completed([pool.submit(run,c,args.refresh) for c in items]):print(*future.result(),flush=True)
