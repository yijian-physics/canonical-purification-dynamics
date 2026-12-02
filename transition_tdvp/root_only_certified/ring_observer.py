"""Offline ring scoring and separate root-only certificate evaluation on stored tensors."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import gzip
import hashlib
import json
from types import SimpleNamespace
import numpy as np

from .ring_native import OUT,Case,load,fetch,_json
from .ring_tt import positivity,dot
from .initial_bounds import uniform_odd_initial_bound
from .trace_bounds import fro
from .certificate import CertificateState,native_interval
from ..spcg_galerkin_scaling.ring_reference import references
from ..adaptive_stabilized.scan_tdvp import parity_round
from ..swssb import make_swssb


def vector(x):
    """Explicit independent observer only. Never imported by the numerical controller."""
    data=x.a[0][0]
    for a in x.a[1:]:data=(data@a.reshape(a.shape[0],-1)).reshape(-1,a.shape[-1])
    return data.ravel()


def as_mpo(x):
    from factor_tdvp.tangent_solver import tn
    out=tn.MPS(x.n)
    out.tensors=[]
    for a in x.a:
        w=np.zeros((a.shape[0],4,a.shape[2]))
        w[:,::3,:]=a
        out.tensors.append(w)
    return out


def write(path,rows):
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wt") as f:
        for r in rows:f.write(json.dumps(r,default=_json,allow_nan=False,separators=(",",":"))+"\n")
    tmp.replace(path)


def actual(folder,refresh=False):
    dest=folder/"score.jsonl.gz"
    if dest.exists() and not refresh:return
    rows=load(folder);c=Case(**rows[0]["case"])
    rr=[r for r in rows if "checkpoint" in r]
    times=[r["t"] for r in rr];out=[]
    start=perf_counter()
    with np.load(folder/"path.npz") as data:
        if c.n<=20:
            for row,p in zip(rr,references(c.n,c.alpha,c.prep,times)):
                x=vector(fetch(data,row["checkpoint"],c.n));rho=x*x
                rf=np.sqrt(np.maximum(0.,p))
                cp=np.linalg.norm(x-rf);neg=np.linalg.norm(np.minimum(x,0))
                rec=dict(t=row["t"],observation=bool(row.get("observation")),cp=cp,density_l1=np.linalg.norm(rho-p,1),
                    density_fro=np.linalg.norm(rho-p),absolute_cp=np.linalg.norm(abs(x)-rf),negative=neg,sector_leak=float(np.linalg.norm(x[(np.unpackbits(np.arange(len(x),dtype=">u4").view(np.uint8)).reshape(-1,32).sum(axis=1)%2)==0])),
                    sign_identity=cp**2-np.linalg.norm(np.abs(x)-rf)**2-4*np.maximum(-x,0.)@rf,
                    trace_drift=float(x@x)-1,actual_bond=row["root_bond"],kind="explicit_population_observer")
                if row.get("observation") and c.n<=16:
                    cuts=[np.linalg.svd(rf.reshape(2**j,-1),compute_uv=False) for j in range(1,c.n)]
                    tts,_,_=parity_round(rf,c.n,c.chi)
                    rec.update(floor=max(np.linalg.norm(s[c.chi:]) for s in cuts),odd_ttsvd=np.linalg.norm(tts-rf))
                out.append(rec)
        else:
            from ..spcg_galerkin_scaling.tensor_reference import uniformized_grid,ring_score
            # Independent stochastic-series observer. Exponential tail gets loose
            # at late t; do not manufacture a signed score from local probabilities.
            chosen=[r for r in rr if r.get("observation") and r["t"]<=.31]
            if len(chosen):
                model=make_swssb(c.n,c.alpha)
                series=uniformized_grid(model,[r["t"] for r in chosen],cap=16,tail_rtol=1e-12)
                for row,target in zip(chosen,series):
                    x=fetch(data,row["checkpoint"],c.n);low,_,_=positivity(x,visits=c.sign_budget)
                    m=ring_score(model,row["t"],as_mpo(x),low,target)
                    out.append(dict(t=row["t"],observation=True,kind="independent_TT_series",**m))
    write(dest,out+[dict(resource_seconds=perf_counter()-start)])


def certificate(folder,refresh=False,reuse_defects=False):
    dest=folder/"certificate.jsonl.gz"
    source_digest=hashlib.sha256((folder/"path.npz").read_bytes()).hexdigest()
    cached=None
    if dest.exists() and not refresh:
        with gzip.open(dest,"rt") as f:
            stored=list(map(json.loads,f))
        if stored[0].get("tensor_archive_sha256")==source_digest:
            if stored[0].get("norm_caps"):return
            if reuse_defects:cached=stored
    rows=load(folder);c=Case(**rows[0]["case"])
    if c.prep!="uniform":return
    rr=[r for r in rows if "checkpoint" in r]
    dims=2**(c.n-1);model=SimpleNamespace(n=c.n,alpha=c.alpha)
    if cached and [v["t"] for v in cached if "t" in v]!=[r["t"] for r in rr]:
        cached=None
    start=perf_counter()
    with np.load(folder/"path.npz") as data:
        prev=fetch(data,0,c.n);last=0.
        initial=uniform_odd_initial_bound(prev)
        ledger=CertificateState(density=initial["density"],cp_bound=initial["cp"])
        out=[dict(t=0.,initial_moments=True,norm_caps=True,tensor_archive_sha256=source_digest,**initial)]
        for index,row in enumerate(rr[1:],1):
            x=fetch(data,row["checkpoint"],c.n);time=row["t"]
            low,_,_=positivity(x,visits=c.sign_budget)
            methods=("density","root","hermite") if c.n<=8 else ("hermite",)
            if cached:
                # The path and generator are unchanged in this replay. Reuse the
                # archived per-interval polynomial bounds; recompute every
                # endpoint sign, norm, initial term, and cumulative quantity.
                info={k:v for k,v in cached[index].items() if k not in
                      ("density","cp","root_lower","observation","t")}
                if info["rank_bound"]!=dims:raise ValueError("cached defect support mismatch")
                info["root_norm"]=fro(x.a)
            else:
                info=native_interval(prev.a,x.a,time-last,model,methods=methods,diagonal=True,
                                     odd_support=True,rank=dims,work=16 if c.n<=10 else 24)
            ledger=ledger.propose(time,info,root_lower=low,true_root_lower=dims**-.5*np.exp(-c.n*time/2),rank=dims)
            out.append(dict(t=time,density=ledger.density,cp=ledger.cp_bound,root_lower=low,observation=bool(row.get("observation")),**info))
            last=time;prev=x
    elapsed=perf_counter()-start
    resources=dict(resource_seconds=elapsed)
    if cached:
        resources.update(resource_seconds=elapsed+cached[-1]["resource_seconds"],initial_and_endpoint_replay_seconds=elapsed)
    write(dest,out+[resources])


def certificate_case(c):
    return (c.prep=="uniform" and (
        (c.n in (6,8) and c.alpha in (.44,.46) and c.chi in (4,8) and c.T in (.5,8.) and c.h>=.1) or
        (c.n==10 and c.alpha==.44 and c.T==8. and c.arm=="G") or
        (c.n in (16,20,32) and c.alpha==.44 and c.chi in (2,4) and c.rtol>=1e-5)))


def run(item):
    folder,task,refresh=item
    if task=="score":actual(folder,refresh)
    else:certificate(folder,refresh,reuse_defects=task=="endpoint-replay")
    return folder.name


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("task",choices=["score","certificate","endpoint-replay"]);p.add_argument("--workers",type=int,default=2)
    p.add_argument("--refresh",action="store_true");p.add_argument("--max-n",type=int,default=32)
    args=p.parse_args();files=[]
    for folder in sorted(OUT.iterdir()):
        if not (folder/"run.jsonl.gz").exists():continue
        c=Case(**load(folder)[0]["case"])
        if c.n<=args.max_n and (args.task=="score" or certificate_case(c)):
            files.append((folder,args.task,args.refresh))
    with ProcessPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(run,item) for item in files]):print(f.result(),flush=True)
