"""Matched one-step resets and within-support perturbations, distinct from production."""
import argparse
import json
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .ring_reference import OUT,references
from .ring_runs import Case,generator,integrate,midpoint,scores
from ..adaptive_stabilized.scan_tdvp import parity,parity_round


def trial(arg):
    n,alpha,chi=arg
    gen=generator(n,alpha)
    h=.05
    times=(.2,2.,8.)
    reference=dict(zip([v for t in times for v in (t,t+h)],
                       references(n,alpha,"uniform",[v for t in times for v in (t,t+h)])))
    records=[]
    for arm in ("A-PCG","G-P"):
        c=Case(n,alpha,chi,arm)
        for row,state in integrate(c):
            t=row.get("end",row["t"])
            if state is None or t not in times or not row.get("observation"):continue
            reset=parity_round(np.sqrt(np.maximum(reference[t],0.)),n,chi)[:2]
            rng=np.random.default_rng(20261130)
            # A multiplicative perturbation leaves unoccupied states exactly zero.
            delta=reset[0]*rng.standard_normal(2**n)
            delta-=reset[0]*(reset[0]@delta)
            delta*=1e-5/np.linalg.norm(delta)
            pert=parity_round(reset[0]+delta,n,chi)[:2]
            finals={}
            for mode,initial in (("trajectory",state),("reset",reset),("perturbed_reset",pert)):
                end,audit=midpoint(initial,h,c,gen)
                finals[mode]=end[0]
                records.append(dict(n=n,alpha=alpha,chi=chi,arm=arm,t=t,h=h,input=mode,
                                    start_cp=scores(initial[0],reference[t])["cp"],
                                    end_cp=scores(end[0],reference[t+h])["cp"] if not audit["reason"] else None,
                                    status=audit["reason"] or "complete",
                                    input_displacement=float(np.linalg.norm(initial[0]-reset[0]))))
            records[-1].update(output_displacement=float(np.linalg.norm(finals["perturbed_reset"]-finals["reset"])),
                               amplification=float(np.linalg.norm(finals["perturbed_reset"]-finals["reset"])/np.linalg.norm(pert[0]-reset[0])))
    return records


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    items=list(product((6,8,10),(.15,.44,.8),(4,8)))
    with ProcessPoolExecutor(args.workers) as pool, (OUT/"reset_perturbation.jsonl").open("w") as f:
        for rows in pool.map(trial,items):
            for r in rows:f.write(json.dumps(r,allow_nan=False)+"\n")
