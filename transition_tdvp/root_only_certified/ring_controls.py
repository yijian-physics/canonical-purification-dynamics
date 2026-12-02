"""Frozen native prefix reductions and independent examination of a rejected N=14 root."""
import json
from time import perf_counter
import numpy as np
from .ring_native import OUT,load,fetch,Case,_json
from .ring_tt import FAST_REDUCE,add,rounded,uniform,_intervals
from .ring_solver import force
from .ring_observer import vector


def stored(folder,t):
    rows=load(folder);c=Case(**rows[0]["case"])
    row=next(r for r in rows if "checkpoint" in r and abs(r["t"]-t)<1e-9)
    with np.load(folder/"path.npz") as data:x=fetch(data,row["checkpoint"],c.n)
    return c,x


def main():
    folder=next(f for f in OUT.glob("N14_a0.44_D32_G_product_T8_h0.1_w96*") if "_fromsign" not in f.name);c,x=stored(folder,1.)
    bench=[]
    for fast in (False,True):
        token=FAST_REDUCE.set(fast)
        try:
            start=perf_counter();v,info=force(x,.44,"A",96,1e-6);seconds=perf_counter()-start
            q=dict(prefix=fast,seconds=seconds,info=info);arr=vector(v)
            if fast:q["velocity_discrepancy"]=np.linalg.norm(arr-cold)
            else:cold=arr
            bench.append(q)
        finally:FAST_REDUCE.reset(token)
    (OUT.parent/"ring_prefix_control.json").write_text(json.dumps(dict(source=folder.name,t=1.,runs=bench),default=_json,indent=2)+"\n")
    folder=next(f for f in OUT.glob("N14_a0.44_D28_G_product_T8_h0.1_w96*sign256") if "_fromsign" not in f.name)
    c,x=stored(folder,5.4);trial=x;rows=[]
    for h in (c.h/2,c.h):
        v,info=force(trial,c.alpha,"G",c.work,c.rtol,sign_budget=c.sign_budget)
        trial,_=rounded(add(x,v,h),c.chi,normalize=True)
        odd=vector(uniform(c.n))!=0
        row=dict(h=h,offline_actual_minimum=float(vector(trial)[odd].min()),
            intervals=[dict(block=b,budget=budget,lower=lo,upper=hi,used=used)
                        for b,budget in ((4,256),(4,512),(6,256))
                        for lo,hi,used in [_intervals(trial,1e-14,budget,b)]])
        rows.append(row)
    (OUT.parent/"ring_sign_control.json").write_text(json.dumps(dict(source=folder.name,start=5.4,stages=rows),indent=2)+"\n")


if __name__=="__main__":main()
