"""Independent trajectory bound and partial B validation for the stress runs."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from ..adaptive_spatial_siip.crossing import exposure, save, rss
from ..adaptive_spatial_siip.crossing_pair import digest
from ..adaptive_spatial_siip.crossing_reference import _gate, _rot, metrics, GUARD, matrix, physical_prefix
from ..dynamical_markov.model import X, terms
from ..dynamical_markov.spatial_reference import chain_distance
from ..compact_siip import adaptive, scaling

HERE=Path(__file__).resolve().parent
OUT=HERE/"prefix_data"
SECONDS=60.
CLOCKS=(.001,.01)


def radius(n,t):
    """Hellinger error bound for a single Strang layer on random-unitary trajectories."""
    m=n//2
    # Each odd-index Z intersects two XX bonds, ZZ intersects four.
    cdx=4*(n-1)*(.8+2*.5)**2
    cxd=4*(m*.8*2**2+(m-1)*.5*4**2)
    strang=t**3*(cdx/24+cxd/12)
    mu=.15*(n-1)*t
    kicks=.5*t*t*4*(.8*2+2*.5*4)*np.sqrt(mu+mu*mu)
    return np.sqrt(2.)*(strang+kicks)


def reference(n,t,done=0,partial=0.):
    """Compose the independent physical split from gates and mixed edge probabilities."""
    h,l=terms(n,.5)
    y=[np.array([1.,0.,0.,0.]).reshape(1,4,1)]*n
    q=-.5*np.expm1(-.3*t)
    law=np.array([(1-q)**2,q*(1-q),q*(1-q),q*q])
    flip=np.kron(X,X)
    ops=[]
    for a,b in ((0,0),(0,1),(1,0),(1,1)):
        ops.append(np.kron(np.kron(flip if a else np.eye(4),flip if a^b else np.eye(4)),flip if b else np.eye(4)))
    for j in range(n//2):
        p=-np.expm1(-t) if j<done else partial if j==done else 0.
        w=np.sqrt((1-p)*law+p*law[::-1])
        _gate(y,2*j,3,sum(c*A for c,A in zip(w,ops)))
    for j,(c,op) in enumerate(h):
        _rot(y,min(op),max(op),op,(t if j<len(l) else t/2)*c)
    return y


def overlap():
    for n in (5,7,9):
        for t in (*CLOCKS,.024736842105263158,.04):
            for done in range(n//2+1):
                a=matrix(reference(n,t,done))
                b=physical_prefix(n,.5,t,done-1,finish=True)
                err=np.linalg.norm(a-b)
                yield dict(n=n,t=t,done=done,raw=err,radius=radius(n,t),guard=GUARD)


def read(file):
    with (gzip.open(file,"rt") if file.suffix==".gz" else file.open()) as f:
        return list(csv.DictReader(f))


def stress(arm,n):
    group="cross_base" if arm=="baseline" else "cross_candidate"
    return read(HERE/group/f"stress_candidate_{n}_0.5_0"/"steps.csv.gz")


def run(arm,n,cache):
    solver=adaptive if arm=="baseline" else scaling
    records=[]
    log=[]
    for j,entry in enumerate(stress(arm,n)):
        with np.load(cache/f"scaling-stress-{arm}-{n}"/f"a_{j}.npz") as data:
            t=data["t"].item()
            y=[data[f"arr_{i}"] for i in range(n)]
        assert entry["digest"]==digest([(t,y)]) and t==float(entry["t"])
        def score(z,k,u,p,idx):
            tick=perf_counter()
            err=chain_distance(z,reference(n,t,max(0,k),p))
            drift,skew=metrics(z)
            records.append(dict(arm=arm,n=n,t=t,k=k,u=u,p=p,idx=idx,error=err,
              guard=GUARD,radius=radius(n,t),upper=err+GUARD+radius(n,t),
              digest=digest([(t,z)]),ranks=" ".join(str(b.shape[2]) for b in z),
              drift=drift,skew=skew,observer_s=perf_counter()-tick))
            return err
        err=score(y,-1,0.,0.,j)
        assert abs(err-float(entry["error"]))<1.e-9
        if t not in CLOCKS:
            continue
        tick=perf_counter()
        z=[a.copy() for a in y]
        stop,det=exposure(t,9.)
        assert not det
        charged=perf_counter()-tick
        for k in range(n//2):
            if charged>=SECONDS:
                break
            tick=perf_counter()
            states,s=solver.expose(z,{2*k:X,2*k+2:X},stop,seconds=SECONDS-charged)
            charged+=perf_counter()-tick
            log.append(dict(t=t,k=k,charged_s=charged,elapsed_a=float(entry["elapsed_s"]),
                count=len(states),solver=solver.__name__,budget=SECONDS,rss=rss(),
                **{q:v for q,v in s.items() if np.isscalar(v)}))
            for idx,(u,zy) in enumerate(states):
                p=-np.expm1(-t) if u==stop else -.5*np.expm1(-2*u)
                score(zy,k,u,p,idx)
            if s["status"]!="complete":
                break
            z=states[-1][1]
        print(arm,n,t,len(log),charged,log[-1]["status"],flush=True)
    path=OUT/f"{arm}_{n}"
    path.mkdir(exist_ok=False,parents=True)
    save(path/"steps.csv.gz",records)
    save(path/"calls.csv",log)
    (path/"source.txt").write_text(hashlib.sha256(Path(__file__).read_bytes()).hexdigest()+"\n")


def audit():
    control=read(OUT/"overlap.csv")
    assert len(control)==48
    assert {(int(r["n"]),float(r["t"]),int(r["done"])) for r in control}=={
        (n,t,j) for n in (5,7,9) for t in (*CLOCKS,.024736842105263158,.04) for j in range(n//2+1)}
    assert all(0<=float(r["raw"])<float(r["radius"])+GUARD and
        float(r["radius"])==radius(int(r["n"]),float(r["t"])) for r in control)
    summary=[]
    for arm in ("baseline","candidate"):
        for n in (17,33,65):
            d=OUT/f"{arm}_{n}"
            assert (d/"source.txt").read_text().strip()==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            rows,calls=read(d/"steps.csv.gz"),read(d/"calls.csv")
            a={float(r["t"]):r for r in rows if int(r["k"])==-1}
            original=stress(arm,n)
            assert list(a)==[float(r["t"]) for r in original]
            valid=0.
            intact=True
            for ref,r in zip(original,a.values()):
                assert ref["digest"]==r["digest"] and abs(float(r["error"])-float(ref["error"]))<1.e-9
                intact &= float(r["upper"])<.01
                if intact:
                    valid=float(r["t"])
            for r in rows:
                t=float(r["t"])
                assert t in a and int(r["n"])==n and r["arm"]==arm
                assert float(r["radius"])==radius(n,t) and float(r["guard"])==GUARD
                assert float(r["error"])>=0 and abs(float(r["upper"])-float(r["error"])-GUARD-radius(n,t))<1e-14
            assert len(rows)==len(a)+sum(int(c["count"]) for c in calls)
            for t in CLOCKS:
                if t not in a:
                    continue
                cs=[c for c in calls if float(c["t"])==t]
                assert cs
                prev=a[t]
                for k,c in enumerate(cs):
                    assert int(c["k"])==k and float(c["budget"])==SECONDS
                    assert c["solver"]==(adaptive if arm=="baseline" else scaling).__name__
                    part=[r for r in rows if float(r["t"])==t and int(r["k"])==k]
                    assert [int(r["idx"]) for r in part]==list(range(int(c["count"])))
                    assert part[0]["digest"]==prev["digest"] and float(part[0]["u"])==0.
                    assert all(float(q["u"])>float(p["u"]) for p,q in zip(part,part[1:]))
                    for r in part:
                        assert abs(float(r["p"])+.5*np.expm1(-2*float(r["u"])))<1.e-14
                    prev=part[-1]
                    if c["status"]=="complete":
                        assert abs(float(prev["u"])-exposure(t,9.)[0])<1.e-13
                    else:
                        assert c==cs[-1]
                upper=max(float(r["upper"]) for r in rows if float(r["t"])==t)
                done=sum(c["status"]=="complete" for c in cs)
                summary.append(dict(arm=arm,n=n,verified_A=valid,last_A=max(a),A_upper=a[max(a)]["upper"],
                    t=t,B_complete=done,B_needed=n//2,B_upper=upper,
                    B_pass=done==n//2 and valid>=t and upper<.01,
                    status=cs[-1]["status"],A_s=cs[-1]["elapsed_a"],B_s=cs[-1]["charged_s"]))
    save(OUT/"summary.csv",summary)
    print(len(control),"split checks,",len(summary),"partial layers")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("role",choices=["baseline","candidate","overlap","audit"])
    parser.add_argument("--n",type=int,choices=[17,33,65])
    parser.add_argument("--cache",type=Path,default=Path("/private/tmp"))
    args=parser.parse_args()
    if args.role=="overlap":
        save(OUT/"overlap.csv",list(overlap()))
    elif args.role=="audit":
        audit()
    else:
        run(args.role,args.n,args.cache)
