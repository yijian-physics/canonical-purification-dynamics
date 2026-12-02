"""Exact-arithmetic, exponential-cost observer for archived small odd TT rings.

All tensors and checkpoint times are interpreted as their stored binary
rationals. The requested decimal alpha is exact. No reference trajectory is
read. Rounded output is outward, to a 12-decimal-place grid.
"""
from fractions import Fraction as F
import argparse
import hashlib
from collections import defaultdict
from math import isqrt,lcm
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .ring_native import OUT,Case,load,fetch

SCALE=1<<112
DEC=10**12
def up_decimal(x):
    num=(x.numerator*DEC+x.denominator-1)//x.denominator
    return f"{num//DEC}.{num%DEC:012d}"


def sqrt_bounds(q):
    if q<0: raise ValueError("negative radicand")
    m=isqrt((q.numerator*SCALE*SCALE)//q.denominator)
    exact=m*m*q.denominator==q.numerator*SCALE*SCALE
    return F(m,SCALE),F(m+int(not exact),SCALE)


def words(n):return [i for i in range(1<<n) if bin(i).count("1")%2]


def amplitudes(train):
    """Evaluate all amplitudes as integers with a common power-of-two denominator."""
    v=np.ones((1,1),dtype=object);den=1
    for a in train.a:
        if not np.isrealobj(a):raise ValueError("real TT required")
        fractions=[float(z).as_integer_ratio() for z in a.flat]
        scale=max(d for _,d in fractions)
        core=np.array([i*(scale//d) for i,d in fractions],dtype=object).reshape(a.shape)
        v=(v@core.reshape(a.shape[0],-1)).reshape(-1,a.shape[-1])
        den*=scale
    v=v.ravel().tolist()
    if any(x for i,x in enumerate(v) if bin(i).count("1")%2==0):raise ValueError("even-sector leakage")
    return [v[i] for i in words(train.n)],den


def generator(n,alpha):
    states=words(n);indices={v:i for i,v in enumerate(states)}
    denom=lcm(12*alpha.denominator,(1-alpha).denominator)
    cols=[]
    for k,v in enumerate(states):
        col=defaultdict(int)
        for j in range(n):
            bits=[1<<(n-1-(j+o)%n) for o in (-1,0,1)]
            if v&bits[1]:
                rate=int(denom*(1-alpha));col[indices[v^bits[0]^bits[1]]]+=rate;col[k]-=rate
            pattern=sum((4>>i) for i,mask in enumerate(bits) if v&mask)
            group=(0,) if pattern==0 else (1,2,4,7) if pattern in (1,2,4,7) else (3,5,6)
            rate=int(denom*alpha/len(group))
            for end in group:
                flip=sum(b for i,b in enumerate(bits) if (pattern^end)&(4>>i))
                col[indices[v^flip]]+=rate;col[k]-=rate
        assert sum(col.values())==0 and all(rate>=0 for dst,rate in col.items() if dst!=k)
        cols.append([(i,a) for i,a in col.items() if a])
    return cols,denom


def taylor(cols,gd,x,d,h,cutoff=F(1,10**26),maximum=64):
    term=[v*v for v in x];series=term[:];den=d*d
    for k in range(1,maximum+2):
        tmp=[0]*len(term)
        for src,col in enumerate(cols):
            for dst,a in col:tmp[dst]+=a*term[src]
        term=[v*h.numerator for v in tmp];step=k*h.denominator*gd
        tail=F(sum(map(abs,term)),den*step)
        if tail<=cutoff or k>maximum:return series,den,tail,k-1
        series=[a*step+b for a,b in zip(series,term)];den*=step
    raise AssertionError


def distance(x,d,prob,pd):
    total=F()
    for v,p in zip(x,prob):
        l,u=sqrt_bounds(F(max(p,0),pd))
        amp=F(abs(v),d)
        total+=max(abs(amp-l),abs(amp-u))**2
    return sqrt_bounds(total)[1]


def observe(folder):
    started=perf_counter()
    rows=load(folder);c=Case(**rows[0]["case"])
    if c.prep!="uniform":raise ValueError("requires explicit initial density bound for perturbed seed")
    G,gd=generator(c.n,F(str(c.alpha)))
    result=[]
    with np.load(folder/"path.npz") as data:
        for r in (r for r in rows if "checkpoint" in r):
            x,d=amplitudes(fetch(data,r["checkpoint"],c.n))
            now=F(r["t"])
            if (not result and now!=0) or (result and now<=prev):
                raise ValueError("checkpoint times must start at zero and strictly increase")
            if not result:
                m=len(x);total=distance(x,d,[1]*m,m)
                density=sum(abs(F(v*v,d*d)-F(1,m)) for v in x);degree=None;inc=total
            else:
                q,qd,tail,degree=taylor(G,gd,old,od,now-prev)
                clip=F(sum(-min(v,0) for v in q),qd)
                inc=distance(x,d,q,qd)+sqrt_bounds(tail+clip)[1]
                total+=inc
                density+=sum(abs(F(u*u,d*d)-F(v,qd)) for u,v in zip(x,q))+tail
            sign=2*sqrt_bounds(F(sum(min(0,v)**2 for v in x),d*d))[1]
            cert=sign+min(total,sqrt_bounds(density)[1])
            result.append(dict(t=float(now),cp_upper=up_decimal(cert),density_upper=up_decimal(density),
                terminal_sign_upper=up_decimal(sign),local_root_increment_upper=up_decimal(inc),degree=degree))
            prev,old,od=now,x,d
    return dict(case=c.name,seconds=perf_counter()-started,arithmetic="integer/dyadic outward brackets",rows=result)


def selected(c):
    return (c.n==6 and c.alpha==.44 and c.T==8 and c.chi in (4,8) and c.arm in ("A","G") and
        (c.h==.2 and c.mesh=="legacy" or c.chi==8 and c.h in (.0125,.025,.05)) and c.metric=="product" and c.adaptive=="fixed" or
        c.n in (6,8) and c.adaptive.startswith("strict") and c.T<=.5 and c.alpha==.44)


if __name__=="__main__":
    ap=argparse.ArgumentParser(__doc__);ap.add_argument("folders",nargs="*");args=ap.parse_args()
    dest=Path(__file__).with_name("results")/"rational_ring";dest.mkdir(exist_ok=True)
    for folder in (map(Path,args.folders) if args.folders else sorted(OUT.iterdir())):
        if not (folder/"run.jsonl.gz").exists():continue
        c=Case(**load(folder)[0]["case"])
        if not args.folders and not selected(c):continue
        path=dest/(folder.name+".json")
        source_hash=hashlib.sha256((folder/"path.npz").read_bytes()).hexdigest()
        journal_hash=hashlib.sha256((folder/"run.jsonl.gz").read_bytes()).hexdigest()
        if path.exists():
            cached=json.loads(path.read_text())
            if cached.get("tensor_sha256")==source_hash and cached.get("journal_sha256")==journal_hash:continue
        out=observe(folder);out.update(tensor_sha256=source_hash,journal_sha256=journal_hash)
        path.write_text(json.dumps(out,separators=(",",":"))+"\n")
        print(out["case"],out["rows"][-1]["cp_upper"],flush=True)
