"""Run, journal, and separately score odd diagonal tensor-only SWSSB trajectories."""
import argparse
from dataclasses import dataclass,asdict
from pathlib import Path
from time import perf_counter
import gzip
import json
import os
import resource
import sys
import numpy as np
from .ring_solver import force
from .ring_tt import uniform,rounded,add,stable_norm,positivity,Train,FAST_REDUCE

OUT=Path(__file__).parent/"results"/"ring_native"
COMMON=(0.,.1,.2,.5,1.,2.,4.,6.,8.,16.,32.,64.,128.)


@dataclass(frozen=True)
class Case:
    n:int
    alpha:float
    chi:int
    arm:str
    T:float=8.
    h:float=.2
    work:int=16
    metric:str="product"
    rtol:float=1e-7
    budget:int=100
    max_steps:int=1000
    seconds:int=180
    adaptive:str="fixed"
    local_tol:float=1e-4
    warm:bool=False
    guard:str="residual"
    prep:str="uniform"
    max_work:int=0
    mesh:str="new"
    sign_budget:int=96
    continuation_seconds:int=0
    exact_prefix:bool=False
    prior_sign_budget:int=0
    @property
    def name(self):
        return f"N{self.n}_a{self.alpha:g}_D{self.chi}_{self.arm}_{self.metric}_T{self.T:g}_h{self.h:g}_w{self.work}_r{self.rtol:g}_{self.adaptive}_{self.local_tol:g}_{self.guard}"+("_warm" if self.warm else "")+("_local" if self.prep!="uniform" else "")+(f"_maxw{self.max_work}" if self.max_work else "")+("_legacy" if self.mesh=="legacy" else "")+(f"_sign{self.sign_budget}" if self.sign_budget!=96 else "")+(f"_plus{self.continuation_seconds}" if self.continuation_seconds else "")+("_prefix" if self.exact_prefix else "")+(f"_fromsign{self.prior_sign_budget}" if self.prior_sign_budget else "")


def midpoint(x,c,h,warm,deadline):
    token=FAST_REDUCE.set(c.exact_prefix)
    try:return _midpoint(x,c,h,warm,deadline)
    finally:FAST_REDUCE.reset(token)


def _midpoint(x,c,h,warm,deadline):
    trial=x;stages=[];first=None
    for dt in (h/2,h):
        if perf_counter()>deadline:return x,None,stages,"wall_budget",0.,None
        try:k,a=force(trial,c.alpha,c.arm,c.work,c.rtol,c.budget,c.metric,warm if c.warm else None,c.guard,c.sign_budget)
        except (ArithmeticError,np.linalg.LinAlgError) as e:return x,None,stages,str(e),0.,None
        stages.append(a)
        work=c.work
        while not a["converged"] and work<c.max_work and perf_counter()<deadline:
            work=min(2*work,c.max_work)
            k,a=force(trial,c.alpha,c.arm,work,c.rtol,c.budget,c.metric,warm if c.warm else None,c.guard,c.sign_budget)
            a["work_retry"]=True;stages.append(a)
        if not a["converged"]:return x,None,stages,"force_budget",0.,None
        used=add(x,k,dt)
        trial,cut=rounded(used,c.chi,normalize=True)
        a["discarded"]=cut
        lo,hi,cost=positivity(trial,visits=c.sign_budget)
        a.update(stored_lower=lo,stored_upper=hi,stored_psd_splits=cost)
        if lo<=0:return x,None,stages,"uncertified_stored_sign",0.,None
        if first is None:first=k
        warm=k
    diff=h*stable_norm(add(k,first,-1.))/2 if c.adaptive=="embedded" else 0.
    return trial,k,stages,"",diff,None


def evolve(c,initial=None,start_time=0.,start_index=0):
    if c.adaptive.startswith("strict"):
        from .ring_strict import evolve_strict
        yield from evolve_strict(c,initial)
        return
    x=uniform(c.n) if initial is None else initial
    t=start_time;step=c.h;index=start_index;warm=None
    yield dict(kind="initial",t=t,observation=True),x
    start=perf_counter();deadline=start+c.seconds;rejected=0
    for T in sorted(set([s for s in COMMON if 0<s<c.T and (c.mesh!="legacy" or s!=.1)]+[c.T])):
        while t<T-1e-13:
            if perf_counter()>deadline or index>=c.max_steps:
                yield dict(kind="failed",t=t,reason="wall_budget" if perf_counter()>deadline else "step_budget"),x
                return
            h=min(step,T-t);index+=1
            tri,v,stages,reason,est,_=midpoint(x,c,h,warm,deadline)
            half=None
            if c.adaptive=="doubling" and not reason:
                xa,va,sa,reason,_,_=midpoint(x,c,h/2,warm,deadline)
                stages.extend(sa)
                if not reason:
                    xb,v,sb,reason,_,_=midpoint(xa,c,h/2,va,deadline)
                    stages.extend(sb)
                    if not reason:
                        est=stable_norm(add(xb,tri,-1.))/(1 if any(q.get("discarded",0.)>c.local_tol for q in stages) else 3)
                        tri=xb;half=xa
            if not reason and c.adaptive!="fixed" and est>c.local_tol:reason="step_estimate"
            row=dict(kind="attempt",t=t,h=h,index=index,accepted=not reason,stages=stages,estimate=est,reason=reason,
                     elapsed=perf_counter()-start)
            if reason:
                yield row,x
                rejected+=1
                if c.adaptive=="fixed" or rejected>=5 or reason=="wall_budget":
                    yield dict(kind="failed",t=t,reason=reason),x
                    return
                step=h/2
            else:
                if half is not None:yield dict(kind="half",t=t+h/2,observation=False),half
                t=min(T,t+h);x=tri;warm=v;rejected=0
                row.update(t=t,observation=abs(t-T)<1e-12,root_bond=x.bond)
                yield row,x
                if c.adaptive!="fixed":step=min(c.h,h*np.clip(.85*(c.local_tol/max(est,1e-20))**(1/(2 if c.adaptive=="embedded" else 3)),.6,2))
    yield dict(kind="completed",t=t),x


def _json(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)


def run(c,refresh=False,initial=None):
    if c.continuation_seconds:
        from .ring_resume import continue_native
        return continue_native(c,refresh)
    folder=OUT/c.name
    folder.mkdir(parents=True,exist_ok=True)
    logfile=folder/"run.jsonl.gz";storage=folder/"path.npz"
    if logfile.exists() and storage.exists() and not refresh:return c.name,"cached"
    opened=perf_counter();store={};records=[]
    journal=folder/"journal.partial"
    with journal.open("w") as dest:
        def save(r):
            records.append(r);dest.write(json.dumps(r,default=_json,separators=(",",":"))+"\n");dest.flush()
        save(dict(kind="configuration",case=asdict(c),seed="analytic uniform odd" if initial is None else "prepared local stationary perturbation",
                  representation="physical-two TT, coincident odd bra/ket charges",witness="none; interval PSD",
                  no_reference_during_evolution=True))
        for r,x in evolve(c,initial):
            if r["kind"] in ("initial","half") or r.get("accepted"):
                k=sum(1 for v in records if "checkpoint" in v)
                r.update(checkpoint=k,root_bond=x.bond)
                store[f"x{k}"],store[f"q{k}"]=pack(x)
            save(r)
        save(dict(kind="resources",seconds=perf_counter()-opened,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=="darwin" else 1024)))
    np.savez_compressed(storage.with_name("path.tmp.npz"),**store);storage.with_name("path.tmp.npz").replace(storage)
    with gzip.open(logfile.with_suffix(".tmp"),"wb",compresslevel=5) as f:f.write(journal.read_bytes())
    logfile.with_suffix(".tmp").replace(logfile);journal.unlink()
    return c.name,records[-2]["kind"],records[-2]["t"]


def load(folder):
    with gzip.open(folder/"run.jsonl.gz","rt") as f:rows=[json.loads(l) for l in f]
    return rows


def pack(x):
    charges=np.concatenate([np.r_[q,2].astype(np.uint8) for q in x.q])
    values=[]
    for core,left,right in zip(x.a,x.q,x.q[1:]):
        mask=(left[:,None,None]^np.arange(2)[None,:,None])==right[None,None,:]
        if np.any(core[~mask]):raise ValueError("nonzero coefficient outside declared sector")
        values.append(core[mask])
    return np.concatenate(values),charges


def fetch(data,k,n):
    if f"q{k}" in data:
        labels=data[f"q{k}"];v=data[f"x{k}"]
        stops=np.flatnonzero(labels==2);charges=[];start=0
        for end in stops:
            charges.append(labels[start:end].astype(int));start=end+1
        if len(charges)!=n+1:raise ValueError("invalid stored charge sequence")
        cores=[];offset=0
        for left,right in zip(charges,charges[1:]):
            mask=(left[:,None,None]^np.arange(2)[None,:,None])==right[None,None,:]
            count=np.count_nonzero(mask);core=np.zeros(mask.shape);core[mask]=v[offset:offset+count]
            cores.append(core);offset+=count
        if offset!=len(v):raise ValueError("invalid stored tensor length")
        return Train(cores,charges)
    return Train([data[f"x{k}_{j}"] for j in range(n)],[data[f"q{k}_{j}"] for j in range(n+1)])


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--case",required=True)
    p.add_argument("--refresh",action="store_true")
    args=p.parse_args()
    print(run(Case(**json.loads(args.case)),args.refresh),flush=True)
