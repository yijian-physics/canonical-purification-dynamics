"""Independent translation-lumped ring references, Schmidt tails and CMI geometries."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import argparse
import gzip
import json
import os
import numpy as np
from scipy.sparse.linalg import expm_multiply
from ..swssb import _ring_orbits, _generator, make_swssb, stationary_populations, _entropy, _marginal
from ..adaptive_stabilized.scan_reference import profiles
from ..adaptive_stabilized.scan_tdvp import parity_round

OUT=Path(__file__).with_name("results")/"ring"
TIMES=(0.,.2,.5,1.,2.,4.,6.,8.)
RATES=(.15,.30,.40,.42,.44,.46,.48,.50,.65,.80)
CORE=(.15,.44,.80)
TARGETS=(.01,.001,.0001,.00001)


def rates(n):
    return RATES if n<=12 else CORE


def caps(n):
    full=2**(n//2)
    grid=(2,4,6,8,10,12,14,16,20,24,28,32,40,48,64,80,96,128)
    return tuple(c for c in grid if c<=full)


@lru_cache(maxsize=6)
def model_source(n,alpha,prep):
    if prep=="local":
        m=make_swssb(n,alpha)
        return m.generator,m.initial,lambda z:z
    odd,rep,index,count=_ring_orbits(n)
    gen=_generator(n,alpha,rep,index)
    orbit=index[odd]
    def unpack(z):
        p=np.zeros(2**n)
        p[odd]=(z/count)[orbit]
        return p
    return gen,count.astype(float)/len(odd),unpack


def references(n,alpha,prep,times):
    gen,mass,unpack=model_source(n,alpha,prep)
    t=0.
    for end in times:
        if end>t: mass=expm_multiply((end-t)*gen,mass)
        if end<t: raise ValueError("nonchronological observations")
        t=end
        yield unpack(mass)


def split_refs(n,alpha,prep):
    return OUT/"references"/f"{prep}-{n}-{alpha:g}.jsonl.gz"


def reference_case(case):
    n,alpha,prep=case
    dest=split_refs(*case)
    if dest.exists():return
    times=(0.,.25,.5) if prep=="local" else TIMES+(16.,32.,64.,128.)
    # On larger rings a sparse direct stationary solve may require substantial fill-in.
    steady=stationary_populations(n,alpha) if n<=14 else None
    rec=[]
    for t,p in zip(times,references(n,alpha,prep,times)):
        x=np.sqrt(np.maximum(p,0))
        spectra=[]
        for cut in range(1,n):
            # Translation and exchanging the two sides imply identical sorted spectra
            # at complementary cuts on the uniform ring, but not on the local input.
            if prep=="uniform" and cut>n//2:
                spectra.append(spectra[n-cut-1])
                continue
            s=np.linalg.svd(x.reshape(2**cut,-1),compute_uv=False)
            weights=s**2
            weights=weights[weights>0]
            spectra.append(dict(s=s.tolist(),S1=float(-weights@np.log(weights)),
                                S2=float(-np.log(weights@weights))))
        bybond={}
        # For very large rings calculate actual sequential TT-SVD only on a nested subset
        # of bonds and times, while all spectra are retained on every sampled time.
        compression=(caps(n) if n<=12 else ((4,8,16,32) if n<=16 else (4,16)))
        for c in caps(n):
            floor=max(np.linalg.norm(z["s"][c:]) for z in spectra)
            achieved=None
            if c in compression and (n<=12 or t in (.2,8.,128.)):
                y,_,_=parity_round(x,n,c)
                achieved=float(np.linalg.norm(y-x))
            bybond[c]=dict(floor=float(floor),odd_ttsvd=achieved)
        # Local endpoint blocks of size two, with a traced exterior on the opposite arc.
        cmi2={}
        ent=lambda sites:_entropy(_marginal(p,sites,n))
        for b in range(max(0,(n-5)//2+1)):
            a=[0,1];buf=list(range(2,2+b));c=[2+b,3+b]
            cmi2[b]=float(ent(a+buf)+ent(buf+c)-ent(buf)-ent(a+buf+c))
        rec.append(dict(n=n,alpha=alpha,prep=prep,t=t,schmidt=spectra,bonds=bybond,
                        norm=float(p.sum()),min_p=float(p.min()),stationary_l1=None if steady is None else float(np.linalg.norm(p-steady,1)),
                        local_two_site_ends=cmi2,**profiles(p,n)))
    if steady is not None:
        residual=float(np.linalg.norm(_generator_residual(n,alpha,steady),1))
        for r in rec:r["stationary_residual_l1"]=residual
    tmp=dest.with_suffix(".part")
    with gzip.open(tmp,"wt") as f:
        for r in rec:f.write(json.dumps(r,allow_nan=False)+"\n")
    os.replace(tmp,dest)


def _generator_residual(n,alpha,steady):
    gen,_,_=model_source(n,alpha,"uniform")
    odd,_,index,_=_ring_orbits(n)
    return gen@np.bincount(index[odd],weights=steady[odd])


def design():
    for n in (6,8,10,12,14,16,18,20):
        for alpha in rates(n):
            yield n,alpha,"uniform"
            if alpha in CORE and n<=12: yield n,alpha,"local"


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--workers",type=int,default=2)
    a.add_argument("--sizes",type=int,nargs="+",default=[6,8,10,12,14,16,18,20])
    args=a.parse_args()
    (OUT/"references").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for _ in pool.map(reference_case,[c for c in design() if c[0] in args.sizes]):pass
