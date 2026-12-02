"""Matched root-only diagonal odd trajectories and offline exact-reference scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import dataclass,asdict
from functools import lru_cache
import gzip
import json
import os
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import expm_multiply
from ..swssb import swssb_generator,make_swssb
from ..adaptive_stabilized.scan_tdvp import parity_round,parity
from .ring_reference import OUT,TIMES,CORE,RATES,TARGETS,references,split_refs
from .ring_force import forces


@dataclass(frozen=True)
class Case:
    n:int
    alpha:float
    chi:int
    method:str
    stop:float=8.
    tol:float=1e-4
    rtol:float=1e-7
    fixed:float=0.
    prep:str="uniform"

    @property
    def name(self):
        return f"{self.prep}-N{self.n}-a{self.alpha:g}-D{self.chi}-{self.method}-T{self.stop:g}-t{self.tol:g}-r{self.rtol:g}-h{self.fixed:g}"

    def times(self):
        grid=(0.,.25,.5) if self.prep=="local" else TIMES+(16.,32.,64.,128.)
        return sorted({t for t in grid if t<self.stop}|{self.stop})


def grid(group):
    methods=("A-PCG","G-P")
    if group=="smoke":
        for arm in ("E-A","E-G","A-PCG","G-P","G-I","G-product"):
            yield Case(6,.44,4,arm,fixed=.2)
    elif group=="small":
        for n in (6,8):
            for a in RATES:
                for c in ((2,4,6,8) if n==6 else (4,8,10,12,16)):
                    for m in methods: yield Case(n,a,c,m)
    elif group=="medium":
        for n in (10,12):
            for a in (.15,.42,.44,.46,.8):
                for c in (4,8,10,12,16,20,24,32):
                    for m in methods:yield Case(n,a,c,m)
    elif group=="large":
        for a in CORE:
            for n,c,t in ((14,4,8.),(14,12,2.),(14,24,.5),(16,4,.5),(18,4,.2)):
                for m in methods:yield Case(n,a,c,m,stop=t)
    elif group=="extend":
        for a in CORE:
            for n,c,t in [(14,c,8.) for c in (8,12,16,20,24,32)]+[(16,4,8.),(16,8,2.)]:
                for m in methods: yield Case(n,a,c,m,stop=t)
        for m in methods: yield Case(20,.44,4,m,stop=.2,tol=1e-3)
    elif group=="late":
        for n in (6,8,10,12):
            for a in CORE:
                with gzip.open(split_refs(n,a,"uniform"),"rt") as f:
                    rows=[json.loads(k) for k in f]
                t=next((r["t"] for r in rows if r["t"]>=8 and r["stationary_l1"]<=1e-4),128.)
                for m in methods:
                    yield Case(n,a,4,m,stop=t)
                    yield Case(n,a,4,m,prep="local",stop=.5)
    elif group=="refine":
        for n,a,c in [(6,.44,4),(6,.44,8),(8,.15,8),(8,.44,8),(8,.44,16),(8,.8,8),
                      (10,.44,16),(12,.15,20),(12,.44,24),(12,.8,20)]:
            for m in methods:
                for tol in (1e-3,1e-5,1e-6):
                    yield Case(n,a,c,m,tol=tol,rtol=1e-9)
    elif group=="cold":
        for n in (6,8,12,14):
            for a in CORE:
                for cap in ((4,8) if n<12 else (4,24)):
                    yield Case(n,a,cap,"G-P0")
    elif group=="upper":
        for m in methods:yield Case(16,.44,32,m)
        for m in methods:
            for tol in (1e-4,1e-5):yield Case(14,.44,28,m,tol=tol,rtol=1e-7 if tol==1e-4 else 1e-9)
    elif group=="holdout":
        for n,cap in ((6,8),(8,12),(10,20),(12,24)):
            for a in (.42,.46):
                for chi in (4,cap):
                    for m in methods:yield Case(n,a,chi,m,tol=1e-5,rtol=1e-9)
    elif group=="fixed":
        for n in (6,8):
            for c in (4,8):
                for h in (.2,.1):
                    for m in ("A-PCG","G-I","G-P","G-LSMR","E-A","E-G"):
                        yield Case(n,.44,c,m,fixed=h)
    else:raise ValueError(group)


@lru_cache(maxsize=2)
def generator(n,a):
    if n<=14:return swssb_generator(n,a)
    # Large explicit-vector tier. Apply local channels directly to a periodic tensor,
    # avoiding an O(N*2**N)-edge assembled sparse matrix.
    from ..swssb import ABSORB,SCRAMBLE
    maps=[]
    for j in range(n):
        for sites,kernel,rate in (((j-1,j),ABSORB,1-a),((j-1,j,j+1),SCRAMBLE,a)):
            axes=[s%n for s in sites]
            axes+= [i for i in range(n) if i not in axes]
            maps.append((axes,np.argsort(axes),rate*kernel))
    class Local:
        def __matmul__(self,p):
            src=p.reshape((2,)*n)
            y=-n*p.copy()
            for order,back,k in maps:
                term=(k@src.transpose(order).reshape(len(k),-1)).reshape(src.shape)
                y+=term.transpose(back).ravel()
            return y
    return Local()


def midpoint(state,h,c,gen):
    x,cores=state
    reports=[]
    path=dict(stages=reports,negative=0.,cut=0.,opening=False,reason="")
    trial=x
    for dt in (.5*h,h):
        rhs=gen@(trial*trial)
        odd=parity(c.n).astype(bool)
        # Positive full support within the odd block is required for the PCG metric.
        # On an actual kernel source the shared diagonal physical channel acts from
        # the incoming numerical state. Never use the independent observation trajectory.
        small=np.abs(trial)<=1e-12*np.max(abs(trial))
        if np.linalg.norm(rhs[small])>1e-10:
            if c.n>14:
                path["reason"]="opening_unavailable_at_large_size"
                return state,path
            density=expm_multiply(h*gen,x*x)
            if np.count_nonzero(density>1e-16*density.max())>np.count_nonzero(x*x>1e-16*np.max(x*x)):
                trial,cores,_=parity_round(np.sqrt(np.maximum(density,0)),c.n,c.chi)
                path.update(opening=True,negative=float(np.linalg.norm(np.minimum(trial,0))))
                return (trial,cores),path
            path["reason"]="incompatible_unconfirmed"
            return state,path
        if np.min(trial[odd])<=1e-12*np.max(abs(trial)):
            path["reason"]="signed_or_unresolved_odd"
            return state,path
        v,info=forces(trial,cores,rhs,c.method,rtol=c.rtol)
        reports.append(info)
        if not info["converged"]:
            path["reason"]="force_budget"
            return state,path
        raw=x+dt*v
        trial,cores,_=parity_round(raw,c.n,c.chi)
        path["cut"]=max(path["cut"],float(np.linalg.norm(trial-raw)))
        path["negative"]=max(path["negative"],float(np.linalg.norm(np.minimum(trial,0))))
        if path["negative"]>1e-11:
            path["reason"]="negative_after_storage"
            return state,path
    return (trial,cores),path


def integrate(c):
    gen=generator(c.n,c.alpha)
    initial=(np.sqrt(make_swssb(c.n,c.alpha).initial) if c.prep=="local"
             else parity(c.n)/np.sqrt(2**(c.n-1)))
    x,cores,_=parity_round(initial,c.n,c.chi)
    state=(x,cores)
    yield dict(kind="initial",t=0.,observation=True),state
    t=0.;h=c.fixed or .2; tries=0
    for target in c.times()[1:]:
        while t<target:
            dt=min(h,target-t)
            if abs(target-t-dt)<8*np.finfo(float).eps*max(1.,target):dt=target-t
            paths=[]
            trial,coarse=midpoint(state,dt,c,gen);paths.append(coarse)
            reasons=[coarse["reason"]] if coarse["reason"] else []
            fine=trial;diff=est=0.
            if not c.fixed and not reasons:
                fine=state
                for _ in range(2):
                    fine,rec=midpoint(fine,dt/2,c,gen);paths.append(rec)
                    if rec["reason"]:
                        reasons.append(rec["reason"]);break
                if not reasons:
                    diff=float(np.linalg.norm(trial[0]-fine[0]))
                    rough=any(p["opening"] or p["cut"]>max(c.tol,1e-7) for p in paths)
                    est=diff/(1 if rough else 3)
                    if est>c.tol:reasons.append("step_doubling")
            tries+=1
            row=dict(kind="attempt",t=t,h=dt,accepted=not reasons,reasons=reasons,paths=paths,
                     root_difference=diff,estimate=est)
            if reasons:
                yield row,None
                if c.fixed or dt<=1e-6 or tries>=4000:
                    yield dict(kind="failed",t=t,observation=False,reason=reasons),state
                    return
                h=max(1e-6,dt*min(.5,max(.2,.85*(c.tol/max(est,1e-30))**(1/3))))
                continue
            state=fine;t=target if dt==target-t else t+dt
            row.update(end=t,observation=t==target,realized_chi=max(core.shape[-1] for core in fine[1]))
            yield row,state
            if not c.fixed:h=min(.4,dt*min(2.,max(.5,.85*(c.tol/max(est,1e-30))**(1/3))))


def scores(x,p):
    y=np.sqrt(np.maximum(p,0.));rho=x*x
    d=rho-p;neg=np.minimum(x,0.)
    err=np.linalg.norm(x-y); mag=np.linalg.norm(np.abs(x)-y)
    sign=-4*neg@y
    return dict(cp=float(err),absolute=float(mag),density_l1=float(np.linalg.norm(d,1)),
                density_fro=float(np.linalg.norm(d)),negative=float(np.linalg.norm(neg)),
                odd_defect=float(np.linalg.norm(x[parity(int(np.log2(len(x))))==0])),
                trace_drift=float(rho.sum()-1.),min_eigenvalue=float(x.min()),
                sign_identity_residual=float(err**2-mag**2-sign),
                abs_move_identity_residual=float(np.linalg.norm(x-abs(x))-2*np.linalg.norm(neg)))


def run(c,refresh=False):
    dest=OUT/"runs"/(c.name+".jsonl.gz")
    if dest.exists() and not refresh:return c.name
    rows=[];samples=[];snapshots=[]
    start=perf_counter()
    for row,state in integrate(c):
        rows.append(row)
        if state is None:continue
        t=row.get("end",row["t"])
        if c.n<=10 or row.get("observation") or row["kind"]=="failed":
            samples.append((len(rows)-1,t,state[0].copy()))
        if (row.get("observation") and t in (.2,2.,8.) and c.prep=="uniform" and not c.fixed
            and c.tol==1e-4 and c.n<=14 and c.alpha in (.15,.42,.44,.46,.80)):
            snapshots.append((len(rows)-1,t,state))
    sec=perf_counter()-start
    for (idx,t,x),p in zip(samples,references(c.n,c.alpha,c.prep,[s[1] for s in samples])):
        rows[idx]["score"]=scores(x,p)
    for i,t,(x,cores) in snapshots:
        rhs=generator(c.n,c.alpha)@(x*x)
        rows[i]["frozen"]=forces(x,cores,rhs,c.method,rtol=c.rtol,diagnostics=True)[1]
    header=dict(kind="config",case=asdict(c),name=c.name,elapsed_integration_s=sec,held_out=c.alpha in (.42,.46),
                internal_scored=c.n<=10,ref="orbit sparse exponential" if c.prep=="uniform" else "full population sparse exponential",
                witness="none; explicit occupied-entry positivity check",support="diagonal + exact odd")
    temporary=dest.with_name(dest.name+f".{os.getpid()}.partial")
    with gzip.open(temporary,"wt",compresslevel=4) as f:
        for row in [header]+rows:f.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
    os.replace(temporary,dest)
    return c.name


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups",nargs="+",choices=("smoke","small","medium","large","extend","late","fixed","refine","holdout","upper","cold"))
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--sizes",nargs="+",type=int)
    p.add_argument("--refresh",action="store_true")
    args=p.parse_args()
    (OUT/"runs").mkdir(parents=True,exist_ok=True)
    cases=list(dict.fromkeys(c for g in args.groups for c in grid(g) if not args.sizes or c.n in args.sizes))
    with ProcessPoolExecutor(args.workers) as pool:
        jobs={pool.submit(run,c,args.refresh):c for c in cases}
        for i,f in enumerate(as_completed(jobs),1):
            f.result()
            if i%20==0 or i==len(jobs):print(i,len(jobs),flush=True)
