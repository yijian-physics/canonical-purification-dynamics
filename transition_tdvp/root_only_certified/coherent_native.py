"""Root-only coherent trajectories, offline scoring, and reproducible work ceilings."""
import argparse
from dataclasses import asdict,dataclass
import gzip
import json
from pathlib import Path
import resource
import signal
import sys
from time import perf_counter
import zipfile
import numpy as np
from factor_tdvp.tangent_solver import tn
from ..coherent import make_s120,make_fermion
from .coherent_opening import prepare
from .coherent_algebra import white_test
from .coherent_force import stage_force

OUT=Path(__file__).with_name("results")/"coherent_native"

@dataclass(frozen=True)
class Config:
    model:str="s120"
    n:int=4
    chi:int=16
    arm:str="S-II-P"
    metric:str="product"
    seed:float=.001
    stop:float=.5
    ratio:float=.25
    max_h:float=.025
    work:int=16
    maxiter:int=96
    force_tol:float=1e-7
    local_tol:float=1e-4
    preparation:str="native"
    warm:bool=True
    wall:float=150.
    attempts:int=120
    range_mode:str="project_each"

    def __post_init__(self):
        if self.model not in ("fermion","s120") or self.arm not in ("S-II-P","S-PCG"):
            raise ValueError("unknown coherent model or force prescription")
        if self.n<2 or min(self.chi,self.work,self.maxiter,self.attempts)<1:
            raise ValueError("positive resource budgets and two physical sites required")
        if not 0<self.seed<=self.stop or min(self.max_h,self.ratio,self.local_tol,self.force_tol,self.wall)<=0:
            raise ValueError("invalid opening, time or tolerance")
        if self.range_mode not in ("project_each","invariant"):
            raise ValueError("unknown range policy")

    @property
    def id(self):
        params=asdict(self)
        if self.range_mode=="project_each":params.pop("range_mode")
        return "_".join(str(x) for x in params.values())

def evolve(cfg,strict_target=None,observation_times=None):
    # Keep accepted roots if startup or one matvec exhausts the allocation.
    # POSIX delivers the alarm upon return from a non-interruptible BLAS call.
    def timeout(signum,frame):
        raise TimeoutError("wall_budget")
    previous=signal.signal(signal.SIGALRM,timeout)
    t=0.
    signal.setitimer(signal.ITIMER_REAL,cfg.wall)
    try:
        for event,x in _evolve(cfg,strict_target,observation_times):
            if x is not None:t=event["t"]
            yield event,x
    except TimeoutError:
        yield dict(kind="failed",t=t,reason="wall_budget"),None
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)


def _evolve(cfg,strict_target=None,observation_times=None):
    """Independent observations have no path back into this generator."""
    model=(make_fermion if cfg.model=="fermion" else make_s120)(cfg.n)
    start=perf_counter()
    t=0.
    x=tn.vacuum(cfg.n)
    yield dict(kind="initial",t=0.,lower=0.,negative=0.),x
    try:
        x,C,support,seed=prepare(model,cfg.seed,cfg.chi,cfg.work,cfg.preparation)
        C,pos=white_test(x,C,support)
    except (ArithmeticError,ValueError,np.linalg.LinAlgError) as err:
        yield dict(kind="failed",t=0.,reason="opening:"+str(err)),None
        return
    if not pos["ok"]:
        yield dict(kind="failed",t=0.,reason="opening:"+pos["reason"],trial_time=cfg.seed,sign=pos,opening=seed),None
        return
    cert=None
    def assess(ledger,left,right,width,sign,finite=None):
        from .certificate import native_interval
        b=native_interval(left,right,width,model,work=cfg.work)
        inc=b["density_bound"] if finite is None else min(finite,b["density_bound"])
        next_ledger=ledger.propose(ledger.time+width,inc,negative=sign["negative_upper"],
                       root_lower=None if support.dark else sign["lower"],root_norm_upper=b["root_norm"])
        # Spend the density budget in proportion to physical time. Endpoint
        # classification also uses the certified signed-root conversion.
        allowed=strict_target**2*min(1.,next_ledger.time/cfg.stop)
        ok=next_ledger.density<=allowed and next_ledger.cp_bound<=strict_target
        return next_ledger,dict(ok=ok,increment=inc,total=next_ledger.density,density_budget=allowed,
                         cp_bound=next_ledger.cp_bound,negative=sign["negative_upper"],seconds=b["seconds"])
    audit={}
    if strict_target is not None:
        from .certificate import CertificateState
        cert,audit=assess(CertificateState(),tn.vacuum(cfg.n),x,cfg.seed,pos,seed.get("seed_density_bound"))
        if not audit["ok"]:
            yield dict(kind="failed",t=0.,reason="opening_global_budget",trial_time=cfg.seed,certificate=audit),None
            return
    t=cfg.seed
    yield dict(kind="opening",t=t,opening=seed,sign=pos,lower=pos["lower"],negative=pos["negative_upper"],certificate=audit),x
    prior=None
    observation_times=(.002,.004,.01,.02,.05,.1,.25,.5,1.,2.,cfg.stop) if observation_times is None else (*observation_times,cfg.stop)
    targets=sorted(set(z for z in observation_times if t<z<=cfg.stop))
    attempts=0
    for target in targets:
        retry=0
        while t<target:
            if attempts>=cfg.attempts or perf_counter()-start>cfg.wall:
                yield dict(kind="failed",t=t,reason="attempt_budget" if attempts>=cfg.attempts else "wall_budget"),None
                return
            dt=min(target-t,cfg.max_h,t*cfg.ratio)*.5**retry
            if abs(target-t-dt)<2e-15:dt=target-t
            attempts+=1
            logs=[];mid=x;cw=C;pp=pos;prev=prior;reason=""
            try:
                for ratio in (.5,1.):
                    k,f,info=stage_force(mid,model,support,cw,pp["lower"],dt*ratio,cfg,prev if cfg.warm else None)
                    logs.append(info)
                    if not info["ok"]:
                        reason=info["reason"];break
                    trial=tn.add(x,k,beta=dt*ratio)
                    mid=support.store(trial,cfg.chi)
                    info["stored_change"]=tn.distance(mid,tn.scale(trial,1/tn.norm(trial)))
                    cw,pp=white_test(mid,cw,support)
                    info["sign"]=pp
                    if not pp["ok"]:
                        reason=pp["reason"];break
                    prev=f
            except (ArithmeticError,ValueError,np.linalg.LinAlgError) as err:
                reason=str(err)
            proposal=cert
            audit={}
            if not reason and strict_target is not None:
                proposal,audit=assess(cert,x,mid,dt,pp)
                if not audit["ok"]:reason="global_defect_budget"
            if reason:
                yield dict(kind="rejected",t=t,width=dt,stages=logs,reason=reason,certificate=audit),None
                retry+=1
                if retry==(12 if strict_target is not None else 3) or dt<1e-10:
                    yield dict(kind="failed",t=t,reason=reason),None;return
            else:
                x,C,pos,prior,cert=mid,cw,pp,prev,proposal
                t=target if dt==target-t else t+dt
                retry=0
                yield dict(kind="accepted",t=t,width=dt,stages=logs,lower=pos["lower"],negative=pos["negative_upper"],
                           common=t==target,certificate=audit),x


def _dump(v):
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)

def _zip_array(dest,name,val):
    with dest.open(name+".npy","w",force_zip64=True) as f:np.lib.format.write_array(f,np.asarray(val))


def observer(model,x,t):
    from factor_tdvp.tangent_solver import matrix
    from ..evolution import psd_root
    from ..spcg_galerkin_scaling.coherent_reference import gaussian_root_error,spin_density_mpo
    # Small dense independent validation is entirely downstream of the run.
    a=matrix(x)
    if model.fermion:
        ref=model.reference_root(t)
        b=gaussian_root_error(x,model.n,t,64)
        upper,lower=b["upper"],b["lower"]
        rho=model.reference(t)
    else:
        rho=matrix(spin_density_mpo(model.n,t))
        ref=psd_root(rho)
        upper=lower=float(np.linalg.norm(a-ref))
    er=a@a-rho
    eig,U=np.linalg.eigh((a+a.conj().T)/2)
    return dict(cp=float(np.linalg.norm(a-ref)),cp_low=lower,cp_high=upper,
        density_l1=float(np.sum(abs(np.linalg.eigvalsh(er)))),density_fro=float(np.linalg.norm(er)),
        negativity=float(np.linalg.norm(np.minimum(eig,0.))),abs_error=float(np.linalg.norm((U*abs(eig))@U.conj().T-ref)),
        trace_drift=float(abs(np.trace(a@a)-1)),hermiticity=float(np.linalg.norm(a-a.conj().T)))


def run(cfg,refresh=False,strict_target=None):
    OUT.mkdir(parents=True,exist_ok=True)
    key=cfg.id if strict_target is None else cfg.id+"_strict_"+str(strict_target)
    path=OUT/(key+".jsonl.gz")
    if path.exists() and not refresh:return cfg.id,"cached"
    logs=[];states=[];grid=[]
    start=perf_counter()
    partial=path.with_suffix(".partial")
    with partial.open("w") as journal:
        for event,x in evolve(cfg,strict_target):
            event["numerical_s"]=perf_counter()-start
            if x is not None:
                states.append(x);grid.append(event["t"])
                event.update(root_bond=x.bond_dimension(),factor_bond=0)
            logs.append(event)
            journal.write(json.dumps(event,default=_dump,allow_nan=False)+"\n");journal.flush()
    elapsed=perf_counter()-start
    model=(make_fermion if cfg.model=="fermion" else make_s120)(cfg.n)
    j=0;score_start=perf_counter()
    snapshots=OUT/(key+".npz")
    with zipfile.ZipFile(snapshots,"w",compression=zipfile.ZIP_DEFLATED) as z:
        _zip_array(z,"t",grid)
        for event in logs:
            if event["kind"] not in ("opening","accepted","initial"):continue
            x=states[j]
            event["score"]=observer(model,x,grid[j])
            for i,v in enumerate(x.tensors):_zip_array(z,f"x{j}_{i}",v)
            j+=1
    mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    meta=dict(kind="configuration",config=asdict(cfg),strict_target=strict_target,complete=grid[-1]==cfg.stop,attained=grid[-1],seconds=elapsed,
              score_seconds=perf_counter()-score_start,peak_process_mib=mem/(1024**2 if sys.platform=="darwin" else 1024),
              memory_scope="process high-water mark incl offline scoring",accepted=len(states)-1,
              reason=logs[-1].get("reason",""),reference="Gaussian circuit + small dense oracle" if model.fermion else "S125 small dense positive root")
    with gzip.open(path,"wt") as f:
        for r in [meta]+logs:f.write(json.dumps(r,default=_dump,allow_nan=False)+"\n")
    partial.unlink()
    return key,(meta["attained"],meta["reason"],round(elapsed,2))


def design(group):
    from dataclasses import replace
    both=("S-PCG","S-II-P")
    for model in ("s120","fermion"):
        for arm in both:
            base=Config(model=model,arm=arm)
            if group=="primary":yield base
            if group=="coarse":yield replace(base,stop=.02,ratio=.4,max_h=.04)
            if group=="strict_grid":yield replace(base,stop=.004,wall=80,attempts=36)
            if group=="metric" and arm=="S-II-P":yield replace(base,metric="jacobi",stop=.02)
            if group=="controls":
                for metric in ("identity","whitening"):
                    yield replace(base,metric=metric,stop=.02)
                yield replace(base,stop=.02,warm=False)
                yield replace(base,stop=.02,preparation="dense")
            if group=="refine":
                yield replace(base,ratio=.125,max_h=.0125)
                yield replace(base,seed=.0005,stop=.05)
            if group=="extend":yield replace(base,stop=2.,max_h=.07,ratio=.33,wall=180.)
            if group=="refined_long":
                yield replace(base,stop=2.,max_h=.025,ratio=.125,wall=180,attempts=180)
            if group=="restricted_long":
                for cap in (4,8):yield replace(base,chi=cap,stop=2.,max_h=.07,ratio=.33,wall=90)
            if group=="invariant" and model=="fermion" and arm=="S-II-P":
                for n,cap,stop in ((4,16,.02),(5,16,.02),(6,64,.0016)):
                    yield replace(base,n=n,chi=cap,work=cap,maxiter=128,stop=stop,range_mode="invariant",wall=120)
            if group=="n6_spin" and model=="s120":
                yield replace(base,n=6,chi=16,work=32,maxiter=384,stop=.0016,wall=100,attempts=8)
            if group=="n6_tight":
                cap=64 if model=="fermion" else 16
                yield replace(base,n=6,chi=cap,work=cap,maxiter=256,stop=.0016,wall=100,attempts=8)
            if group=="n5_tight":
                yield replace(base,n=5,chi=16,work=24,maxiter=256,stop=.02,wall=180,attempts=45)
            if group=="conditioned":
                yield replace(base,n=5,chi=16,work=24,maxiter=128,metric="whitening",stop=.004,wall=60)
            if group=="fast_larger":
                for n,chi in ((5,4),(5,8),(5,16),(5,32),(6,8),(6,32),(6,64),(8,8),(8,16)):
                    yield replace(base,n=n,chi=chi,work=min(48,max(16,chi)),maxiter=56,stop=.004,wall=30,attempts=12)
            if group=="restricted":
                for cap in (2,4,8):yield replace(base,chi=cap,stop=.5,wall=60)
            if group=="larger":
                for n,chi in ((5,4),(5,16),(6,4),(6,16),(8,4)):
                    yield replace(base,n=n,chi=chi,work=32 if n>=5 else 16,stop=.02,wall=80.,maxiter=56)


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor,as_completed
    pa=argparse.ArgumentParser()
    pa.add_argument("groups",nargs="*")
    pa.add_argument("--strict",type=float);pa.add_argument("--case");pa.add_argument("--workers",type=int,default=2)
    pa.add_argument("--refresh",action="store_true")
    arg=pa.parse_args()
    cases=[Config(**json.loads(arg.case))] if arg.case else [s for g in arg.groups for s in design(g)]
    if not cases:pa.error("provide a design group or --case")
    with ProcessPoolExecutor(arg.workers) as pool:
        for job in as_completed([pool.submit(run,s,arg.refresh,arg.strict) for s in cases]):
            print(*job.result(),flush=True)
