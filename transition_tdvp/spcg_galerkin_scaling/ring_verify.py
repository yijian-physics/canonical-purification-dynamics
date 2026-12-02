"""Time-refine candidate threshold crossings on separate fixed-cap trajectories."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import gzip
import json
from .ring_reference import OUT,TARGETS,CORE
from .ring_runs import Case,grid,run


def threshold_cases():
    # Scan the uniform baseline grids only. This selects independent validation jobs.
    # It does not provide reference information to integration or choose a cap in flight.
    groups={}
    for group in ("small","medium","extend"):
        for c in grid(group):
            if c.stop!=8 or c.alpha not in CORE or c.n>14:continue
            path=OUT/"runs"/(c.name+".jsonl.gz")
            if not path.exists():continue
            with gzip.open(path,"rt") as f:
                rows=[json.loads(line) for line in f]
            obs=[r for r in rows if r.get("observation")]
            if rows[-1]["kind"]=="failed":continue
            groups.setdefault((c.n,c.alpha,c.method),[]).append((c,obs[-1]["score"]["cp"],max(r["score"]["cp"] for r in obs)))
    out=set()
    for cases in groups.values():
        cases.sort(key=lambda t:t[0].chi)
        for eps in TARGETS:
            for metric in (1,2):
                if cases[0][0].n>12 and eps<.001:continue
                winners=[i for i,r in enumerate(cases) if r[metric]<=eps]
                if not winners:continue
                idx=winners[0]
                vals=[idx] if not idx else [idx-1,idx]
                for i in vals:
                    c=cases[i][0]
                    out.add(replace(c,tol=1e-5,rtol=1e-9))
                    if eps<=1e-4 and c.n<=10:out.add(replace(c,tol=1e-6,rtol=1e-9))
    return sorted(out,key=lambda c:(c.n,c.alpha,c.chi,c.tol,c.method))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--sizes",type=int,nargs="+",default=[6,8,10,12,14])
    args=parser.parse_args()
    jobs=[c for c in threshold_cases() if c.n in args.sizes]
    with ProcessPoolExecutor(args.workers) as pool:
        tasks=[pool.submit(run,c) for c in jobs]
        for i,f in enumerate(as_completed(tasks),1):
            f.result()
            if i%20==0 or i==len(tasks):print(i,len(tasks),flush=True)
