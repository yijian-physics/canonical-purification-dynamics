"""Run matched validation trajectories and persist all accepted/rejected attempts."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import gzip
import json
from pathlib import Path
from os import getpid
from time import perf_counter
import traceback
import numpy as np

from factor_tdvp.tangent_solver import matrix
from ..adaptive_stabilized.controller import Config,evolve
from ..adaptive_stabilized.experiments import Experiment,jsonable
from ..exact_solver_comparison.diagnostics import Scorer
from .stage import stage_provider

OUT=Path(__file__).with_name("results")
LOG=OUT/"general"
ARMS=("S-PCG","S-II-P","S-II","E-A","E-II")
PRIMARY=ARMS[:2]


@dataclass(frozen=True)
class Case:
    model:str
    n:int
    chi:int
    arm:str
    stop:float=.5
    alpha:float=.44
    mesh:str="fixed"
    tol:float=1e-4
    seed:float=.001
    linear:float=1e-7
    factor:int=0
    witness:str="davidson"
    growth:int=0
    h:float=.2
    dark:bool=False
    @property
    def name(self):
        return "_".join(str(v) for v in asdict(self).values())
    def model_instance(self):
        return Experiment("",self.model,self.n,self.chi,self.alpha).model_instance()
    def times(self):
        if self.model=="swssb":
            grid=[0,.2,.5,1,2,4,6,8]
        else:
            grid=[0,self.seed,.002,.004,.008,.016,.025,.04,.063,.1,.16,.25,.35,.5,1.,2.]
            if self.mesh=="fine":grid+=list(np.geomspace(self.seed,self.stop,49))
        return sorted(set(float(t) for t in grid+[self.stop] if t<=self.stop))
    def config(self):
        return Config(backend="exact" if self.arm=="E-A" else "pcg",support="odd" if self.model=="swssb" else ("dark" if self.dark else "none"),
            chi_x=self.chi,chi_h=self.factor or self.chi,rtol=0,atol=self.tol,
            adaptive=self.mesh=="adaptive",seed_time=0 if self.model=="swssb" else self.seed,
            h0=self.h,h_max=self.h,force_rtol=self.linear,witness_solver=self.witness,
            chi_max=self.growth or None,chi_h_max=self.growth or None,
            maxiter=100,tight_maxiter=800,max_attempts=450)


def cases(group):
    if group=="primary":
        return [Case(m,4,c,a) for c in (4,16,2,8) for m in ("s120","fermion") for a in PRIMARY]
    if group=="controls":
        return [Case(m,4,c,a) for c in (4,16,2,8) for m in ("s120","fermion") for a in ARMS[2:]]
    if group=="adaptive":
        return [Case(m,4,c,a,stop=t,mesh="adaptive") for c,t in ((4,.5),(16,2.),(2,.5),(8,.5)) for m in ("s120","fermion") for a in PRIMARY]
    if group=="size":
        return [Case(m,n,c,a,stop=t) for n,c,t in ((5,4,.5),(6,4,.16),(5,8,.5),(6,8,.16),(8,4,.004)) for m in ("s120","fermion") for a in PRIMARY]
    if group=="ring":
        return [Case("swssb",6,c,a,stop=8,alpha=r,mesh=mesh) for mesh in ("fixed","adaptive") for c,r in ((4,.44),(4,.15),(4,.8),(8,.44)) for a in (ARMS if mesh=="fixed" else PRIMARY)]
    if group=="sensitivity":
        return [Case(m,4,16,a,**options) for options in (
            dict(mesh="fine"),dict(mesh="adaptive",tol=.001),dict(mesh="adaptive",tol=1e-5,stop=.04),
            dict(mesh="adaptive",tol=1e-6,stop=.016),dict(seed=.0005),dict(linear=1e-5),
            dict(linear=1e-9),dict(witness="projected",stop=.1),dict(factor=4)) for m in ("s120","fermion") for a in PRIMARY]+[
            Case(m,4,2,a,mesh="adaptive",growth=16,stop=.1) for m in ("s120","fermion") for a in PRIMARY]+[
            Case("fermion",4,c,a,dark=True,stop=.1) for c in (4,16) for a in PRIMARY]
    if group=="validation":
        return [Case(m,4,c,a,stop=t,mesh="adaptive",tol=tol,seed=seed) for c,t,tol,seed in (
            (16,.5,2e-5,.001),(16,.5,1e-5,.001),(16,.5,1e-5,.0005),
            (4,.5,1e-5,.001),(2,.5,1e-5,.001),(8,.5,1e-5,.001),
            (16,2.,1e-5,.001)) for m in ("s120","fermion") for a in PRIMARY]
    if group=="force_validation":
        return [Case(m,4,c,a,stop=2. if c==16 else .5,mesh="adaptive",tol=1e-5,linear=1e-9)
                for c in (16,4,2,8) for m in ("s120","fermion") for a in PRIMARY]
    if group=="precision":
        return [Case(m,4,16,a,stop=.5,mesh="adaptive",tol=u,linear=v,seed=w)
                for u,v,w in ((2e-6,1e-7,.001),(1e-6,1e-7,.001),(1e-6,1e-9,.001),(1e-6,1e-7,.0005))
                for m in ("s120","fermion") for a in PRIMARY]
    if group=="full_validation":
        return [Case(m,n,c,arm,stop=t,mesh="adaptive")
                for n,c,t in ((5,16,.04),(6,16,.004),(6,64,.004))
                for m in ("fermion","s120") for arm in ("S-II-P-full","S-PCG")]+[
                Case("fermion",5,16,"E-A",stop=.04,mesh="adaptive")]
    if group=="extra":
        return [Case(m,n,c,a,stop=t,mesh="adaptive",tol=tol) for n,c,t,tol in (
            (5,4,.16,1e-4),(5,16,.04,1e-4),(6,4,.04,1e-4)) for m in ("s120","fermion") for a in PRIMARY]
    raise ValueError(group)


def matvec_limit(spec):
    # Optional five-site high-bond model with a nearly singular full tangent.
    return 50000 if (spec.model,spec.n,spec.chi,spec.arm,spec.mesh)==("fermion",5,16,"S-II-P","adaptive") else None


def count_matvecs(r):
    return sum(solve.get("matvecs",0) for path in r.get("paths",[]) for stage in path["stages"]
               for solve in stage["force"]["solves"])


def resource_stop(time,spec,total):
    return dict(kind="failed",time=time,requested_final=spec.stop,observation=False,status="budget_exhausted",
                reasons=["exploratory_matvec_budget"],matvec_limit=matvec_limit(spec),attempted_matvecs=total)


def run(spec,refresh=False):
    LOG.mkdir(parents=True,exist_ok=True)
    dest=LOG/(spec.name+".jsonl.gz")
    if dest.exists() and not refresh:return spec.name,"cached"
    start=perf_counter()
    config=spec.config()
    scoring_model=spec.model_instance()
    scorers={}
    times=spec.times()
    matvecs=0
    limit=matvec_limit(spec)
    partial=dest.with_suffix(f".{getpid()}.partial")
    with gzip.open(partial,"wt",compresslevel=4) as out:
        def save(row):
            out.write(json.dumps(jsonable(row),allow_nan=False,separators=(",",":"))+"\n")
        save(dict(kind="parameters",spec=asdict(spec),config=asdict(config),times=times,exploratory_matvec_limit=limit))
        try:
            for r,cp in evolve(spec.model_instance(),times,config,stage_force=stage_provider(spec.arm)):
                r=dict(r)
                raw=r.pop("_raw_before_repair",None)
                if r["kind"] in ("initial","accepted"):
                    if cp.chi_x not in scorers:scorers[cp.chi_x]=Scorer(scoring_model,cp.chi_x)
                    score=scorers[cp.chi_x]
                    r["metrics"]=score.score(cp.time,matrix(cp.x),None if cp.h is None else matrix(cp.h))
                    if raw is not None:r["cp_before_repair"]=float(np.linalg.norm(raw-score.reference(cp.time)[1]))
                    r.update(actual_root_bond=cp.x.bond_dimension(),actual_witness_bond=cp.h.bond_dimension() if cp.h else 0)
                    if (spec.arm in PRIMARY and spec.mesh=="fixed" and spec.n<=6 and spec.seed==.001 and
                        spec.witness=="davidson" and spec.linear==1e-7 and not spec.factor and not spec.dark and
                        cp.time in (.04,.25,.5,.2,2.,8.)):
                        folder=OUT/"frozen_inputs"
                        folder.mkdir(exist_ok=True)
                        np.savez_compressed(folder/(spec.name+"_"+str(cp.time)+".npz"),model=spec.model,n=spec.n,
                            cap=spec.chi,time=cp.time,alpha=spec.alpha,arm=spec.arm,
                            **{"x"+str(i):v for i,v in enumerate(cp.x.tensors)})
                save(r)
                out.flush()
                matvecs+=count_matvecs(r)
                if limit and matvecs>=limit and cp.time<spec.stop:
                    r=resource_stop(cp.time,spec,matvecs)
                    save(r)
                    break
            status=r["kind"]
        except Exception as exc:
            save(dict(kind="exception",message=str(exc),backtrace=traceback.format_exc()))
            status="exception:"+str(exc)
        save(dict(kind="resource",elapsed_seconds=perf_counter()-start))
    partial.replace(dest)
    return spec.name,status


def load_case(path):
    with gzip.open(path,"rt") as f:return [json.loads(line) for line in f]


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("groups",nargs="*")
    p.add_argument("--case",help="JSON object with Case fields, for single-case replay")
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--refresh",action="store_true",help="recompute even when the case archive exists")
    args=p.parse_args()
    if not args.case and not args.groups:p.error("specify a group or --case")
    specs=[Case(**json.loads(args.case))] if args.case else list(dict.fromkeys(s for g in args.groups for s in cases(g)))
    with ProcessPoolExecutor(args.workers) as pool:
        for job in as_completed([pool.submit(run,s,args.refresh) for s in specs]):print(*job.result(),flush=True)
