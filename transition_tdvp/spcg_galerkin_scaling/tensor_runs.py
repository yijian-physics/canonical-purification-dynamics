"""Execute, audit and score a matched all-contraction smooth run from the CLI."""
import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from tempfile import NamedTemporaryFile
import numpy as np
from factor_tdvp.tangent_solver import tn, matrix_to_mpo, matrix
from ..swssb import make_swssb
from ..coherent import make_s120, make_fermion, _CREATE, _spin_at
from ..rank_opening import opening_step
from ..evolution import psd_root
from .coherent_reference import gaussian_root_error, spin_density_mpo
from .tensor_evolution import Pair, SmoothSupport, Options, evolve, uniform_pair, times as multiply_thin
from .tensor_reference import uniformized_grid, ring_score, population_score
from ..adaptive_stabilized.scan_reference import populations


def coherent_seed(model,t0,chi=None,chi_h=None):
    """Dense channel bridge only. Its root defines a fixed MPO whitening certificate."""
    n=model.n
    vac=tn.vacuum(n)
    cap=4**(n//2)
    x,h,info=opening_step(model,vac,vac,t0,cap)
    a=matrix(x)
    if model.fermion:
        creation=sum(((-1.)**j/np.sqrt(n))*_spin_at(n,j,_CREATE,True) for j in range(n))
        proj=np.eye(2**n)-(creation@creation.conj().T).toarray()
        kind="dark"
    else:
        proj=np.eye(2**n)
        kind="full"
    eig,U=np.linalg.eigh((proj+proj.T.conj())/2)
    occ=U[:,eig>.5]
    eig,V=np.linalg.eigh(occ.T.conj()@a@occ)
    if eig[0]<=0:raise ValueError("seed is not positive on claimed support")
    U=occ@V
    C=matrix_to_mpo((U*(1/np.sqrt(eig)))@U.conj().T,n)
    supp=SmoothSupport(n,kind,matrix_to_mpo(proj,n),C)
    if chi is not None and x.bond_dimension()>chi:
        x=supp.round(x,chi,True)
    if chi_h is not None and h.bond_dimension()>chi_h:
        h=supp.round(h,chi_h)
    info.update(seed_min_on_support=float(eig[0]),seed_support_leak=supp.leak(x))
    return Pair(t0,x,h),supp,info


def encode(obj):
    if isinstance(obj,np.generic):return obj.item()
    raise TypeError(type(obj).__name__)


def run(name,n,arm,chi,step,steps,adaptive,alpha=.44,seed_time=.001,work=12,chi_h=6,
        force_tol=1e-6,local_tol=1e-4,maxiter=40,legacy_guard=False,dark_pcg=True,witness_solver="davidson",refresh_seed=False,max_attempts=1000,reference_bond=12):
    if min(step,steps,chi,chi_h,work,force_tol,local_tol,maxiter,max_attempts,reference_bond)<=0:
        raise ValueError("positive step, tolerances, iteration limits and bond caps are required")
    if name=="swssb":
        if min(chi,chi_h)<2:raise ValueError("the uniform odd preparation requires root/factor bond at least two")
        model=make_swssb(n,alpha)
        pair,supp=uniform_pair(n)
        opening="analytic uniform odd"
    else:
        model=make_s120(n) if name=="s120" else make_fermion(n)
        pair,supp,opening=coherent_seed(model,seed_time,chi,chi_h)
    supp.legacy_guard=legacy_guard
    supp.dark_pcg=dark_pcg
    supp.refresh_seed=refresh_seed
    cfg=Options(arm,chi,chi_h,work,force_tol,local_tol,maxiter,adaptive,witness_solver=witness_solver,max_attempts=max_attempts)
    grid=[pair.t+i*step for i in range(steps+1)]
    dest=Path(__file__).with_name("results")/"tensor"
    dest.mkdir(exist_ok=True)
    ident=f"{name}_N{n}_{arm}_chi{chi}_h{step:g}_k{steps}_{'adaptive' if adaptive else 'fixed'}_a{alpha:g}"
    ident+=("_pilot" if legacy_guard else f"_w{work}_rtol{force_tol:g}")
    if name=="fermion" and arm=="S-II-P" and dark_pcg:ident+="_occupied"
    if witness_solver!="davidson":ident+="_"+witness_solver
    if refresh_seed:ident+="_refresh"
    if local_tol!=1e-4:ident+=f"_ltol{local_tol:g}"
    if max_attempts!=1000:ident+=f"_lim{max_attempts}"
    if name=="swssb" and reference_bond!=12:ident+=f"_ref{reference_bond}"
    identity=dict(options=asdict(cfg),grid=grid,model=name,n=n,alpha=alpha,legacy_guard=legacy_guard,
                  dark_pcg=dark_pcg,refresh_seed=refresh_seed,reference_bond=reference_bond)
    suffix=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:10]
    out=dest/(ident+"_"+suffix+".jsonl.gz")
    start=perf_counter()
    numerical_t=0.
    held=[]
    # Preserve all finished attempts on an interrupted run. The partial log
    # records attained time during both numerical evolution and offline scoring.
    with NamedTemporaryFile("w",dir=dest,prefix=out.stem+".",suffix=".partial",delete=False) as journal:
        journal.write(json.dumps(dict(kind="configuration",**identity))+"\n")
        for rec,st in evolve(model,pair,grid,supp,cfg):
            now=perf_counter()
            numerical_t+=now-start
            rec.update(numerical_seconds=numerical_t,x_bond=st.x.bond_dimension(),h_bond=st.h.bond_dimension())
            held.append((rec,st))
            journal.write(json.dumps(rec,allow_nan=False,default=encode)+"\n")
            journal.flush()
            start=perf_counter()
    observed=[(rec,st) for rec,st in held if rec["kind"] in ("initial","accepted")]
    times=[st.t for _,st in observed]
    obs_start=perf_counter()
    if name=="swssb":
        exact=populations(n,alpha,"uniform",times) if n<=16 else (None for _ in times)
        for (rec,st),p,ref in zip(observed,exact,uniformized_grid(model,times,reference_bond)):
            met=ring_score(model,st.t,st.x,supp.lower(st.x),ref,witness=st.h)
            if p is not None:met["cp_exact_populations"]=population_score(st.x,p)
            rec["metrics"]=met
    else:
        for rec,st in observed:
            if name=="fermion":
                r=gaussian_root_error(st.x,n,st.t,32)
                rec["metrics"]=dict(cp_lower=r["lower"],cp_upper=r["upper"],gaussian=r)
            else:
                rho=spin_density_mpo(n,st.t)
                err=np.linalg.norm(matrix(st.x)-psd_root(matrix(rho)))
                rec["metrics"]=dict(cp_lower=err,cp_upper=err,cp_dense_spin_root=err,
                                     density_frobenius=tn.distance(rho,multiply_thin(st.x,st.x)))
    last=held[-1][1].t
    meta=dict(kind="configuration",model=name,n=n,arm=arm,alpha=alpha if name=="swssb" else None,
              time_grid=grid,options=asdict(cfg),opening=opening,support=supp.kind,
              reference_bond=reference_bond,reference="Poisson MPO; extra offline populations through N16" if name=="swssb" else
                        "Gaussian Givens MPO" if name=="fermion" else "S125 MPO and offline dense square root",
              dense_evolution=False,dense_startup=name!="swssb",
              legacy_guard=legacy_guard,dark_pcg=dark_pcg,refresh_seed=refresh_seed,completed=last==grid[-1],numerical_seconds=numerical_t,scoring_seconds=perf_counter()-obs_start)
    packed=Path(journal.name+".gz")
    with gzip.open(packed,"wt") as f:
        for row in [meta]+[rec for rec,_ in held]:f.write(json.dumps(row,allow_nan=False,default=encode)+"\n")
    packed.replace(out)
    Path(journal.name).unlink()
    last=observed[-1][0]
    print(ident,meta["completed"],last["time"],last["metrics"],round(numerical_t,2),flush=True)
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",choices=["swssb","fermion","s120"],default="swssb")
    ap.add_argument("--n",type=int,default=6)
    ap.add_argument("--arm",nargs="+",choices=["S-PCG","S-II-P","S-II"],default=["S-PCG","S-II-P"])
    ap.add_argument("--chi",type=int,default=4)
    ap.add_argument("--chi-h",type=int,default=6)
    ap.add_argument("--step",type=float,default=.005)
    ap.add_argument("--steps",type=int,default=2)
    ap.add_argument("--alpha",type=float,default=.44)
    ap.add_argument("--work",type=int,default=12)
    ap.add_argument("--maxiter",type=int,default=40)
    ap.add_argument("--seed-time",type=float,default=.001)
    ap.add_argument("--fixed",action="store_true")
    ap.add_argument("--force-tol",type=float,default=1e-6)
    ap.add_argument("--legacy-guard",action="store_true")
    ap.add_argument("--postmask-dark",action="store_true")
    ap.add_argument("--witness",choices=["davidson","projected"],default="davidson")
    ap.add_argument("--refresh-seed",action="store_true")
    ap.add_argument("--max-attempts",type=int,default=1000)
    ap.add_argument("--reference-bond",type=int,default=12)
    ap.add_argument("--local-tol",type=float,default=1e-4)
    for_trial=ap.parse_args()
    for arm in for_trial.arm:
        run(for_trial.model,for_trial.n,arm,for_trial.chi,for_trial.step,for_trial.steps,not for_trial.fixed,
            for_trial.alpha,for_trial.seed_time,for_trial.work,for_trial.chi_h,maxiter=for_trial.maxiter,force_tol=for_trial.force_tol,legacy_guard=for_trial.legacy_guard,dark_pcg=not for_trial.postmask_dark,witness_solver=for_trial.witness,refresh_seed=for_trial.refresh_seed,max_attempts=for_trial.max_attempts,reference_bond=for_trial.reference_bond,local_tol=for_trial.local_tol)
