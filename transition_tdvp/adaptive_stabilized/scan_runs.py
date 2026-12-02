"""Run the predeclared diagnostic SWSSB grids and write one atomic record per case."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import gzip
import json
import os
from time import perf_counter

import numpy as np
from ..swssb import make_swssb
from .scan_tdvp import integrate, parity
from .scan_reference import (HELD_OUT, LATE_TIMES, LOCAL_TIMES, OUT, RATES, SIZES,
                             TIMES, populations, profiles, caps)


@dataclass(frozen=True)
class ScanCase:
    n: int
    alpha: float
    chi: int
    task: str = "uniform"
    tol: float = 1e-4
    late: float = 0.

    @property
    def filename(self):
        return f"{self.task}-N{self.n}-a{self.alpha:g}-c{self.chi}-tol{self.tol:g}-T{self.late:g}.jsonl.gz"

    @property
    def times(self):
        if self.task == "local":
            return LOCAL_TIMES
        return TIMES+tuple(t for t in LATE_TIMES if t<=self.late)


def design():
    main=[ScanCase(n,alpha,2**k)
          for n in SIZES for alpha in RATES for k in range(1,n//2+1)]
    local=[ScanCase(n,a,2**k,"local")
           for n in SIZES for a in (.15,.44,.8) for k in range(1,n//2+1)]
    refinement=[ScanCase(n,a,chi,tol=tol)
                for n in (6,8) for a in (.15,.40,.44,.48,.80)
                for chi in (4,2**(n//2)) for tol in (1e-3,1e-5,1e-6)]
    # Independent reference times determine only which final observations to request.
    times={}
    with gzip.open(OUT/"reference.jsonl.gz","rt") as f:
        for line in f:
            r=json.loads(line)
            if r["preparation"]=="uniform" and r["time"]>=8 and r["distance_stationary_l1"]<=1e-4:
                times.setdefault((r["n"],r["alpha"]),r["time"])
    late=[ScanCase(n,a,chi,"late",late=times.get((n,a),128.))
          for n in SIZES for a in (.15,.44,.80) for chi in (4,2**(n//2))]
    between=[ScanCase(n,a,c) for n in SIZES for a in RATES for c in caps(n)
             if c & (c-1)]
    full_refine=[ScanCase(n,a,c,tol=1e-5) for n in (10,12) for a in RATES
                 for c in (2**(n//2-1),2**(n//2))]
    return main+local+refinement+late+between+full_refine


def score(x,p,n):
    ref=np.sqrt(np.maximum(p,0.))
    density=x*x
    neg=np.minimum(x,0.)
    ecp=np.linalg.norm(x-ref)
    eabs=np.linalg.norm(np.abs(x)-ref)
    sign=float(-4*(neg@ref))
    return dict(cp=float(ecp),absolute=float(eabs),density_l1=float(np.linalg.norm(density-p,1)),
                density_fro=float(np.linalg.norm(density-p)),negative=float(np.linalg.norm(neg)),
                sign_contribution=sign,sign_residual=float(ecp**2-eabs**2-sign),
                abs_move_residual=float(np.linalg.norm(x-np.abs(x))-2*np.linalg.norm(neg)),
                min_eigenvalue=float(x.min()),trace_drift=float(density.sum()-1.),
                even_weight=float(density[parity(n)==0].sum()),offdiagonal=0.,
                support_defect=float(np.linalg.norm(x[parity(n)==0])),**profiles(density/density.sum(),n))


def run_case(c, refresh=False):
    dest=OUT/"runs"/c.filename
    if dest.exists() and not refresh:
        return c.filename
    # Initial preparation is the only scored object supplied to the integrator.
    # A local perturbation of the stationary ensemble is a separate prescribed preparation.
    initial=(make_swssb(c.n,c.alpha).initial if c.task=="local"
             else parity(c.n).astype(float)/2**(c.n-1))
    raw=[]
    observe=[]
    t0=perf_counter()
    for record,x in integrate(c.n,c.alpha,c.chi,np.sqrt(initial),c.times,c.tol):
        raw.append(record)
        if x is not None:
            observe.append((len(raw)-1,record["time"],x.copy()))
    seconds=perf_counter()-t0
    prep="local" if c.task=="local" else "uniform"
    exact=populations(c.n,c.alpha,prep,[t for _,t,_ in observe])
    for (i,t,x),p in zip(observe,exact):
        raw[i]["score"]=score(x,p,c.n)
    # Report the last accepted time even when the requested final time was not reached.
    status="finished" if raw[-1]["kind"]=="observe" and raw[-1]["time"]==c.times[-1] else "failed"
    header=dict(kind="case",**asdict(c),times=list(c.times),held_out=c.alpha in HELD_OUT,
                backend="Diag-E (odd+diagonal)",status=status,attained=observe[-1][1],
                elapsed_integration_seconds=seconds)
    temp=dest.with_suffix(".part")
    with gzip.open(temp,"wt",compresslevel=5) as f:
        for item in [header]+raw:
            f.write(json.dumps(item,allow_nan=False)+"\n")
    os.replace(temp,dest)
    return c.filename


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--refresh",action="store_true",help="recompute complete files as well as missing cases")
    args=ap.parse_args()
    (OUT/"runs").mkdir(parents=True,exist_ok=True)
    grid=design()
    assert len(grid)==len(set(grid))
    with ProcessPoolExecutor(args.workers) as pool:
        jobs=[pool.submit(run_case,c,args.refresh) for c in grid]
        for i,f in enumerate(as_completed(jobs),1):
            f.result()
            if i%25==0 or i==len(jobs):
                print(f"{i}/{len(jobs)} cases",flush=True)


if __name__=="__main__":
    main()
