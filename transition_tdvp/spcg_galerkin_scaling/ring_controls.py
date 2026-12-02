"""Additional small-system control experiments, outside the production trajectories."""
import json
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from ..adaptive_stabilized.scan_tdvp import parity,parity_round
from .ring_force import forces
from .ring_reference import OUT,CORE,references
from .ring_runs import Case,generator,integrate


def unstructured(x,n,cap):
    rest=x.reshape(1,-1)
    left=np.ones((1,1))
    for j in range(n-1):
        d=rest.shape[0]
        u,s,v=np.linalg.svd(rest.reshape(2*d,-1),full_matrices=False)
        rank=min(cap,np.count_nonzero(s>s[0]*1e-14))
        left=(left@u[:,:rank].reshape(d,2*rank)).reshape(-1,rank)
        rest=s[:rank,None]*v[:rank]
    y=(left@rest).ravel()
    return y/np.linalg.norm(y)


def compress_case(c):
    n,a=c
    out=[]
    for t,p in zip((.2,2.,8.),references(n,a,"uniform",(.2,2.,8.))):
        x=np.sqrt(np.maximum(p,0.))
        for cap in (3,4,8,12,16):
            if cap>2**(n//2):continue
            y=unstructured(x,n,cap)
            z=parity_round(x,n,cap)[0]
            out.append(dict(n=n,alpha=a,t=t,chi=cap,unstructured_error=float(np.linalg.norm(y-x)),
                            charge_error=float(np.linalg.norm(z-x)),unstructured_forbidden=float(np.linalg.norm(y[parity(n)==0])),
                            charge_forbidden=float(np.linalg.norm(z[parity(n)==0]))))
    return out


def compare(c):
    n,a,chi=c
    rows=[]
    for source in ("A-PCG","G-P"):
        for record,state in integrate(Case(n,a,chi,source)):
            t=record.get("end",record["t"])
            if state is None or not record.get("observation") or t not in (.2,2.,8.):continue
            x,cores=state;rhs=generator(n,a)@(x*x)
            direct={m:forces(x,cores,rhs,m)[0] for m in ("E-A","E-G")}
            for method in ("A-PCG","G-I","G-product","G-P","G-P0","G-LSMR"):
                v,info=forces(x,cores,rhs,method)
                approx=direct["E-A" if method=="A-PCG" else "E-G"]
                rows.append(dict(n=n,alpha=a,chi=chi,t=t,state_arm=source,solver=method,
                                 radial_velocity_error=float(np.linalg.norm(v-approx)),
                                 radial_velocity_relative=float(np.linalg.norm(v-approx)/max(np.linalg.norm(approx),1e-12)),
                                 **info))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for fn,items,file in ((compress_case,product((6,8,10,12,14),CORE),"ttsvd_controls.jsonl"),
                              (compare,product((6,8),CORE,(4,8)),"solver_controls.jsonl")):
            with (OUT/file).open("w") as f:
                for batch in pool.map(fn,items):
                    for r in batch:f.write(json.dumps(r,allow_nan=False)+"\n")
