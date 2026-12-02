"""Predeclared finite grids, including negative trials and independent validation cases."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import argparse
import numpy as np
from ..adaptive_stabilized.scan_tdvp import parity_round
from ..swssb import make_swssb
from .ring_native import Case,run
from .ring_tt import Train


def grid(group):
    pairs=lambda n,rate,cap,t,h,work,**kw:[Case(n,rate,cap,a,t,h,work,**kw) for a in ("G","A")]
    out=[]
    if group=="core":
        for n,cap in ((6,4),(6,8),(8,4),(8,8),(8,12)):
            for h in (.2,.05):
                out+=pairs(n,.44,cap,8.,h,16,seconds=180)
    elif group=="threshold":
        for n,cap,alpha in ((10,16,.15),(10,20,.44),(10,16,.8),(12,20,.15),(12,24,.44),(12,20,.8),(14,24,.15),(14,32,.44),(14,24,.8)):
            out+=pairs(n,alpha,cap,8.,.1,32 if n<=12 else 48,seconds=160)
    elif group=="large":
        for n,cap,T,h in ((32,2,.3,.025),(16,4,2.,.1),(20,4,2.,.1),(24,4,1.,.1),(16,8,2.,.1),(16,16,.5,.05)):
            for alpha in ((.44,) if n==32 else (.44,.42,.46)):
                out+=pairs(n,alpha,cap,T,h,max(16,cap*2),seconds=90)
    elif group=="held":
        for n,cap,T in ((8,8,2.),(10,8,1.)):
            for a in (.15,.42,.46,.8):
                out+=pairs(n,a,cap,T,.1,16,seconds=90)
    elif group=="policy":
        for n in (6,8):
            for alpha in (.44,.46):
                for metric,warm in (("product",False),("identity",False),("jacobi",False),("product",True),("lsmr",False)):
                    out.append(Case(n,alpha,4,"G",.5,.1,16,metric=metric,warm=warm))
                for policy in ("fixed","doubling","embedded"):
                    out+=pairs(n,alpha,4,.5,.1,16,adaptive=policy,seconds=90)
                out+=pairs(n,alpha,4,.5,.1,16,guard="forward",seconds=90)
    elif group=="rescue":
        for n,cap,t,h in ((32,2,.3,.025),(16,4,8.,.2),(20,4,4.,.2),(24,4,2.,.2),(16,8,2.,.1)):
            for alpha in ((.44,) if n==32 else (.44,.15,.8)):
                out+=pairs(n,alpha,cap,t,h,24,rtol=1e-5 if n!=32 else 1e-4,max_work=64,seconds=170)
    elif group=="long_threshold":
        for n,cap,a in ((12,24,.44),(12,20,.15),(12,20,.8),(14,32,.44),(14,24,.15),(14,24,.8)):
            for method in ("G","A"):
                out.append(Case(n,a,cap,method,8.,.1,64 if n==12 else 96,rtol=1e-6,max_work=64 if n==12 else 128,seconds=330))
    elif group=="refinements":
        for n,chi,rate,h,work,sec in ((6,8,.44,.025,16,120),(8,12,.44,.025,16,200),(8,16,.44,.05,16,220),
                    (10,16,.44,.05,32,300),(10,20,.44,.05,32,300),(10,24,.44,.05,32,300),
                    (12,24,.44,.05,64,420),(12,28,.44,.05,64,420)):
            out+=pairs(n,rate,chi,8.,h,work,rtol=1e-7 if n<=10 else 1e-6,seconds=sec)
    elif group=="tighter_sign":
        for n,cap,a,arms in ((12,24,.44,("A",)),(14,28,.44,("G",)),(12,20,.15,("A","G")),(14,24,.15,("G",)),(14,24,.8,("G",))):
            for arm in arms:out.append(Case(n,a,cap,arm,8.,.1,64 if n==12 else 96,rtol=1e-6,
                        max_work=64 if n==12 else 128,seconds=620,sign_budget=256))
    elif group=="off_refine":
        for a in (.15,.8):out+=pairs(10,a,16,8.,.05,32,rtol=1e-7,seconds=300)
    elif group=="large_low_bond":
        for n,a in ((16,.44),(20,.44),(24,.44),(32,.44),(16,.15),(16,.8)):
            out+=pairs(n,a,2,8.,.2,24,rtol=1e-4,max_work=48,seconds=230)
    elif group=="frozen_rates":
        for n in (8,10):
            for a in (.15,.42,.44,.46,.8):out+=pairs(n,a,4,2.,.1,32,seconds=110)
    elif group=="fine_full":
        out+=pairs(6,.44,8,8.,.0125,16,rtol=1e-7,seconds=240)
    elif group=="continue_fixed":
        for old in grid("large_low_bond")+grid("refinements")+grid("fine_full")+grid("late")+grid("long_threshold"):
            if ((old.n==32 and old.arm=="A" and old.T==8) or
                (old.n==6 and old.T==8 and old.h in (.025,.0125) and old.arm=="A") or
                (old.n==8 and old.arm=="A" and (old.h==.025 or (old.T>=32 and old.alpha==.44))) or
                (old.n==10 and old.chi in (16,20) and old.h==.05 and old.arm=="A" and old.alpha==.44) or
                (old.n==12 and old.alpha==.44 and old.chi==24 and old.h==.1 and old.arm=="A")):
                out.append(replace(old,continuation_seconds=260))
    elif group=="resolve_sign":
        old=next(c for c in grid("tighter_sign") if c.n==14 and c.alpha==.44)
        out.append(replace(old,prior_sign_budget=256,sign_budget=512,continuation_seconds=300))
    elif group=="finish_refinement":
        old=next(c for c in grid("refinements") if c.n==12 and c.chi==24 and c.arm=="A")
        out.append(replace(old,continuation_seconds=380))
    elif group=="borderline":
        old=next(c for c in grid("long_threshold") if c.n==14 and c.alpha==.44 and c.arm=="G")
        out.append(replace(old,prior_sign_budget=96,sign_budget=1024,continuation_seconds=420))
    elif group=="strict":
        for n,chi,rate,T in ((6,4,.44,.1),(6,8,.44,.1),(8,8,.46,.1),(16,4,.44,.02)):
            for eps in (.01,.001,.0001):
                out+=pairs(n,rate,chi,T,.05,24,adaptive="strict"+str(eps),rtol=1e-6,max_steps=100,seconds=90)
    elif group=="compare":
        for n,cap in ((6,4),(6,8),(8,4),(8,8)):
            out+=pairs(n,.44,cap,8.,.2,16,mesh="legacy")
    elif group=="late":
        for n,cap in ((6,4),(8,4)):
            for alpha in (.15,.44,.8):
                import gzip,json
                from ..spcg_galerkin_scaling.ring_reference import split_refs
                with gzip.open(split_refs(n,alpha,"uniform"),"rt") as f:
                    target=next((r["t"] for line in f for r in [json.loads(line)] if r["t"]>=8 and r["stationary_l1"]<=1e-4),128.)
                out+=pairs(n,alpha,cap,float(target),.2,16,seconds=100)
                out+=pairs(n,alpha,cap,.5,.05,16,prep="local",seconds=100)
    return list(dict.fromkeys(out))


def run_case(c):
    seed=None
    if c.prep=="local":
        # Explicit offline preparation specified by the benchmark. Reconstruct charge
        # labels directly from the allowed tensor entries, without changing the caps.
        rho=make_swssb(c.n,c.alpha).initial
        x,cores,_=parity_round(np.sqrt(np.maximum(rho,0)),c.n,c.chi)
        labels=[np.zeros(1,int)]
        for core in cores:
            ranks=[]
            for k in range(core.shape[-1]):
                i,s=np.unravel_index(np.argmax(abs(core[:,:,k])),core.shape[:2])
                ranks.append(labels[-1][i]^s)
            labels.append(np.array(ranks))
        seed=Train(cores,labels)
    return run(c,initial=seed)


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("groups",nargs="+");p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    cases={c.name:c for group in args.groups for c in grid(group)}.values()
    with ProcessPoolExecutor(args.workers) as pool:
        for job in as_completed([pool.submit(run_case,c) for c in cases]):print(*job.result(),flush=True)
