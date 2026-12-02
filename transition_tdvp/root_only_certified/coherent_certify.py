"""Offline root-only certificate on actual accepted coherent checkpoints; references only score coverage."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip,json,hashlib
from pathlib import Path
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn,matrix
from ..coherent import make_s120,make_fermion
from .coherent_native import OUT,Config,_dump
from .coherent_opening import prepare,audit_stored
from .coherent_algebra import white_test
from .certificate import native_interval,dense_interval,CertificateState

DEST=OUT.parent/"coherent_certificates"
def restore(z,i,n):
    x=tn.MPS(n)
    x.tensors=[z[f"x{i}_{j}"] for j in range(n)]
    x.max_bond=x.bond_dimension()
    x.center=n-1
    return x


def run(path,refresh=False):
    DEST.mkdir(exist_ok=True)
    out=DEST/path.name
    snapshots=OUT/path.name.replace(".jsonl.gz",".npz")
    digest=hashlib.sha256(snapshots.read_bytes()).hexdigest()
    if out.exists() and not refresh:
        with gzip.open(out,"rt") as prior:
            oldmeta=json.loads(next(prior))
            if oldmeta.get("snapshots_sha256")==digest and (
                oldmeta.get("audit_revision")==2 or all(json.loads(line)["metrics"]["native"]["cp"] is not None for line in prior)):
                return path.name,"cached"
    with gzip.open(path,"rt") as f:meta,*raw=map(json.loads,f)
    cfg=Config(**meta["config"])
    model=(make_s120 if cfg.model=="s120" else make_fermion)(cfg.n)
    rows=[r for r in raw if "score" in r]
    # Stored sampled checkpoints define the complete continuous reconstruction.
    methods=("density","root","hermite") if cfg.n<=4 and cfg.metric=="product" and cfg.ratio==.25 else ("hermite",)
    states={k:CertificateState() for k in ("native","dense")}
    entries=[]
    start=perf_counter()
    with np.load(snapshots) as z:
        times=z["t"]
        if list(times)!=[q["t"] for q in rows]:raise ValueError("snapshot times differ")
        prev=restore(z,0,cfg.n)
        if len(times)>1:_,cw,support,_=prepare(model,cfg.seed,cfg.chi,cfg.work,cfg.preparation)
        for i,t in enumerate(times[1:],1):
            cur=restore(z,i,cfg.n)
            h=t-times[i-1]
            batch=dict(native=native_interval(prev,cur,h,model,methods=methods,work=min(64,max(cfg.work,cfg.chi))),
                       dense=dense_interval(matrix(prev),matrix(cur),h,model.rhs,methods=methods,product=(cfg.n<=6)))
            s=rows[i]
            cw,pos=audit_stored(cur,cw,support,cfg.work)
            low=pos["lower"] if pos["ok"] and not support.dark else None
            neg=pos.get("negative_upper")
            metrics={}
            for k,a in batch.items():
                inc=a["density_bound"]
                finite=s.get("opening",{}).get("seed_density_bound")
                if finite is not None:inc=min(inc,finite)
                states[k]=states[k].propose(float(t),inc,negative=neg,root_lower=low,root_norm_upper=a["root_norm"])
                cert=states[k]
                metrics[k]=dict(polynomial_increment=a["density_bound"],increment=inc,cumulative=cert.density,
                                     cp=cert.cp_bound,bounds=a["bounds"],seconds=a["seconds"],work=a["work_bond"])
            actual=s["score"]
            entries.append(dict(time=t,sign=pos,negative_upper=neg,seed_direct=finite,
             actual_cp=actual["cp"],actual_l1=actual["density_l1"],metrics=metrics))
            prev=cur
    with gzip.open(out,"wt") as f:
        f.write(json.dumps(dict(config=meta["config"],attained=meta["attained"],methods=methods,seconds=perf_counter()-start,
             audit_revision=2,snapshots_sha256=digest,strict_target=meta.get("strict_target"),certified_observations=len(entries),blank_reason="no accepted opening" if not entries else ""),default=_dump)+"\n")
        for r in entries:f.write(json.dumps(r,default=_dump,allow_nan=False)+"\n")
    return cfg.id,len(entries)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--match",default="*.jsonl.gz")
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--refresh",action="store_true")
    a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        for fut in as_completed([pool.submit(run,z,a.refresh) for z in sorted(OUT.glob(a.match)) if z.name.endswith(".jsonl.gz")]):print(*fut.result(),flush=True)
