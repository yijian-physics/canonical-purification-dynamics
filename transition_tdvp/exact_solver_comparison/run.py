"""Execute the predeclared grids, writing one compressed JSONL trajectory per case."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import gzip
import os
import json
from pathlib import Path
import numpy as np
from .trajectory import Case, trajectory

RESULTS=Path(__file__).with_name("results")


def cases(group):
    sw=Case("swssb","E0",6,4,40,8.,alpha=.44)
    s=Case("s120","E0",4,16,48,.5,start=.001)
    f=replace(s,model="fermion")
    common=("A0","I","II","E0","E1","Ep","EII","Aw","Ew","A+")
    if group=="primary":
        for base in (s,f,sw):
            for arm in common:
                yield replace(base,arm=arm)
    elif group=="hybrid_controls":
        for base in (sw,s,f):
            for arm in ("A0+target","A+-predictor"):
                yield replace(base,arm=arm)
    elif group=="witness":
        for base in (sw,s):
            for label in ("Aw-exactH","Ew-exactH","I-active","II-active","I-off","E0-passive","II-off"):
                yield replace(base,arm=label)
    elif group=="sector":
        for label in ("I","II","E0","E1","EII","Ep"):
            for constraint in ("diagonal","odd"):
                yield replace(sw,arm=label,constraint=constraint)
    elif group=="swssb":
        for arm in ("A0","I","II","E0","E1","Ep","Aw","A+"):
            for alpha in (.15,.80):
                yield replace(sw,arm=arm,alpha=alpha)
            for steps in (80,160):
                yield replace(sw,arm=arm,steps=steps)
            for steps in (40,80):
                yield replace(sw,arm=arm,steps=steps,chi=8)
        for chi in (4,8):
            yield replace(sw,steps=320,chi=chi)
        yield replace(sw,steps=160,chi=8)
        for label in ("E0","I"):
            yield replace(sw,arm=label,cutoff=1e-10) if label=="E0" else replace(sw,arm=label,rtol=1e-9,maxiter=240)
        yield replace(sw,cutoff=1e-14)
    elif group=="coherent":
        for base in (s,f):
            for label in ("E0","E1","EII","Ep","A0","I","II"):
                for count in (24,96):
                    yield replace(base,arm=label,steps=count)
        for cap,tol in ((240,1e-7),(800,1e-9)):
            yield replace(s,arm="II",maxiter=cap,rtol=tol)
        for label in ("A0","I","II","E0","E1","EII"):
            for bridge in (False,True):
                yield replace(f,arm=label,start=0.,stop=.002,steps=4,bridge=bridge,maxiter=120)
    elif group=="rate_controls":
        for rate in (.15,.44,.80):
            for steps in (40,160):
                yield replace(sw,alpha=rate,steps=steps,constraint="odd_operator")
            for steps in (40,160):
                yield replace(sw,alpha=rate,steps=steps,chi=8)
    elif group=="additional":
        for label in ("I","II","E0","Ep"):
            yield replace(sw,arm=label,constraint="odd_operator")
        for label in ("A0","I","II","E0","E1","EII"):
            for bridge in (False,True):
                yield replace(f,arm=label,start=0.,stop=.002,steps=4,bridge=bridge,maxiter=100)
        for label in ("E0","EII","II"):
            yield replace(f,arm=label,chi=4,steps=24)
    elif group=="size":
        for chi in (4,8,16):
            for label in ("A0","I","II","E0","E1","Ep","Aw","A+"):
                yield Case("swssb_local",label,8,chi,2,.5,alpha=.44)
        for label in ("A0","I","II","E0","E1"):
            yield Case("auxiliary_spin",label,6,64,2,.04,start=.02,rtol=1e-6,maxiter=60)
    else:
        raise ValueError(group)


def plain(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError(type(value).__name__)


def run_one(job):
    case,folder=job
    dest=folder/(case.key()+".jsonl.gz")
    temp=dest.with_suffix(f".{os.getpid()}.partial")
    with gzip.open(temp,"wt",compresslevel=5) as stream:
        for row in trajectory(case):
            stream.write(json.dumps(row,allow_nan=False,default=plain,separators=(",",":"))+"\n")
    temp.replace(dest)
    return case.key()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups",nargs="+",choices=("primary","hybrid_controls","sector","swssb","witness","coherent","size","rate_controls","additional"))
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--output",type=Path,default=RESULTS/"trajectories")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--arm",help="Run only this method label")
    args=p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    jobs=[(c,args.output) for group in args.groups for c in cases(group)
          if (args.arm is None or args.arm==c.arm)
          and not (args.resume and (args.output/(c.key()+".jsonl.gz")).is_file())]
    with ProcessPoolExecutor(args.workers) as pool:
        for key in pool.map(run_one,jobs):
            print(key,flush=True)


if __name__=="__main__":
    main()
