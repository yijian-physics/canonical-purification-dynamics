"""Independent validation and slack analysis on ordinary root-only trajectories.

The scorer receives copies of completed numerical roots. Its reference objects
are constructed after numerical integration. No exact state is passed to a step.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
import numpy as np

from factor_tdvp.tangent_solver import matrix
from ..adaptive_stabilized.controller import evolve
from ..spcg_galerkin_scaling.general import Case
from ..spcg_galerkin_scaling.stage import stage_provider
from ..evolution import psd_root
from .certificate import dense_interval,native_interval,trace_norm,CertificateState,diagonal_odd_view

OUT=Path(__file__).with_name("results")/"certificate_calibration"


def design():
    coherent=[(m,4,cap,.44,a) for m in ("fermion","s120") for cap in (2,16) for a in ("S-PCG","S-II-P")]
    ring=[("swssb",6,4,rate,a) for rate in (.15,.44,.8) for a in ("S-PCG","S-II-P")]
    return coherent+ring


def run_case(spec):
    name,n,chi,alpha,arm=spec
    ring=name=="swssb"
    case=Case(name,n,chi,arm,alpha=alpha,mesh="fixed")
    model=case.model_instance()
    times=[0.,.05,.1,.2,.4,.7,1.,1.5,2.] if ring else [0.,.001,.003,.006,.012,.024,.04,.06,.1,.16,.25]
    h=.1 if ring else .03
    cfg=replace(case.config(),h0=h,h_max=h)
    rank=2**(n-1) if ring else 2**n
    started=perf_counter()
    checkpoints=[];last=None
    for r,cp in evolve(model,times,cfg,stage_force=stage_provider(arm)):
        if r["kind"] in ("initial","accepted"):checkpoints.append(cp)
        last=r
    evolution_seconds=perf_counter()-started
    scorer=case.model_instance()
    initial=matrix(checkpoints[0].x)
    init_error=trace_norm(initial@initial-scorer.initial_density)
    ledger=CertificateState(density=init_error)
    dense_ledger=CertificateState(density=init_error)
    acc={}
    rows=[]
    previous=checkpoints[0]
    for cp in checkpoints[1:]:
        x0,x1=matrix(previous.x),matrix(cp.x)
        step=cp.time-previous.time
        de=dense_interval(x0,x1,step,model.rhs,subdivide=1,audit=True)
        coarse=dense_interval(x0,x1,step,model.rhs)
        jump0=jump1=0.
        if ring:
            # Insert explicit density jumps if the general MPO contains tiny
            # off-diagonal components. The main 2-symbol native ring has none.
            a,jump0=diagonal_odd_view(previous.x)
            b,jump1=diagonal_odd_view(cp.x)
        else:a,b=previous.x,cp.x
        native=native_interval(a,b,step,model,diagonal=ring,odd_support=ring,rank=rank,methods=("density","root","hermite"),
                              subdivide=1,work=32)
        numerical_eig=np.linalg.eigvalsh(x1)
        if ring:
            odd=np.array([bin(i).count("1")%2 for i in range(2**n)],bool)
            view=np.diag(np.where(odd,np.diag(x1),0.))
            view_gap=float(np.min(np.diag(view).real[odd]))
            view_error=float(np.linalg.norm(x1-view))
            # Uniform-odd probability of no Poisson clock event.
            true_low=2**(-(n-1)/2)*np.exp(-n*cp.time/2)
        else:true_low=0.
        low=float(numerical_eig[0])
        neg=float(np.linalg.norm(numerical_eig.clip(max=0.)))
        witness=matrix(cp.h);w=float(np.linalg.norm(x1-witness@witness.conj().T))
        ledger=ledger.propose(cp.time,native["density_bound"]+jump0+jump1,negative=neg,witness=w,root_lower=low,rank=len(x1))
        dense_ledger=dense_ledger.propose(cp.time,de,negative=neg,witness=w,root_lower=low,rank=len(x1))
        if ring:
            # Only the projected Y has exact common odd support. Transport its
            # root bound back to the actual X and retain the physical jump in C.
            view_end=CertificateState(density=ledger.density).propose(1.,0.,root_lower=view_gap,
                                                                 true_root_lower=true_low,rank=rank,normalized=False)
            if view_end.cp_bound is not None:
                ledger=replace(ledger,cp_bound=min(ledger.cp_bound,view_end.cp_bound+view_error))
        exact=scorer.reference(cp.time)
        ref=scorer.reference_root(cp.time) if hasattr(scorer,"reference_root") else psd_root(exact)
        absroot=psd_root(x1@x1)
        observed=float(np.linalg.norm(x1-ref))
        dq=trace_norm(x1@x1-exact)
        # Hermite-specific slack: each factor has its own cumulative numerator,
        # denominator, and zero convention. SQRT conversion below uses actual
        # density distance and removes sign effects from its comparison.
        for k,value in dict(quad=de["quadrature"]["hermite"],trace=de["bounds"]["hermite"]["trace"],
                            native=native["bounds"]["hermite"]["best"]).items():
            acc[k]=acc.get(k,init_error)+value
        def ratio(a,b):return a/b if b>1e-13 else None
        rows.append(dict(sign_bound=ledger.sign_bound,time=cp.time,dt=step,observed_cp=observed,observed_density_l1=dq,negative=neg,witness=w,
            cp_bound=ledger.cp_bound,density_bound=ledger.density,dense_cp_bound=dense_ledger.cp_bound,
            gap_free_bound=2*neg+np.sqrt(ledger.density),support_lower=low,true_lower_from_generator=true_low,
            initial_density_error=init_error,diagonal_boundary_jumps=jump0+jump1,defect_native=native,defect_dense=de,
            unsubdivided=coarse["bounds"],ratios=dict(bernstein_over_integral=ratio(acc["trace"],acc["quad"]),
            integral_over_actual_density=ratio(acc["quad"],dq),trace_bound_over_exact_bernstein=ratio(acc["native"],acc["trace"]),
            gap_free_conversion=ratio(np.sqrt(dq),np.linalg.norm(absroot-ref)),total=ratio(ledger.cp_bound,observed)),
            actual_minus_certificate=observed-ledger.cp_bound,density_minus_certificate=dq-ledger.density))
        previous=cp
    dest=OUT/("_".join(map(str,spec))+".json.gz")
    OUT.mkdir(exist_ok=True)
    with gzip.open(dest,"wt") as f:json.dump(dict(spec=spec,requested=times[-1],attained=previous.time,
        status=last["kind"],reasons=last.get("reasons",[]),evolution_seconds=evolution_seconds,
        initial_density_error=init_error,rows=rows,
        calibration_worker_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=="darwin" else 1024)),f,allow_nan=False)
    return dest.name


def manufactured():
    result=[]
    def rhs(q):return np.diag([.5,.5])*np.trace(q)-q
    initial=np.diag([.83,.17]);T=.6
    for method in ("exact_calibration","root_midpoint"):
        for steps in (5,10,20,40,80,160):
            h=T/steps;x=psd_root(initial)
            sums={k:0. for k in ("root","density","hermite")}
            maxerr=0.
            for i in range(steps):
                t=(i+1)*h
                q=np.eye(2)*.5+(initial-np.eye(2)*.5)*np.exp(-t)
                ref=psd_root(q)
                if method=="exact_calibration":y=ref
                else:
                    v=np.diag(x).copy()
                    def f(z):return (.5-z*z)/(2*z)
                    mid=v+h*f(v)/2;mid/=np.linalg.norm(mid)
                    yn=v+h*f(mid);y=np.diag(yn/np.linalg.norm(yn))
                check=dense_interval(x,y,h,rhs,product=False)
                for key in sums:sums[key]+=check["bounds"][key]["trace"]
                x=y;maxerr=max(maxerr,np.linalg.norm(x-ref))
            result.append(dict(path=method,steps=steps,h=h,final_cp=np.linalg.norm(x-ref),peak_cp=maxerr,integrals=sums))
    return result


def summarize():
    records=[json.load(gzip.open(p,"rt")) for p in sorted(OUT.glob("*.gz"))]
    stats=[]
    for r in records:
        v=r["rows"]
        profile=lambda key:sum(x["defect_native"]["bounds"]["hermite"][key] for x in v)
        stats.append(dict(model=r["spec"][0],n=r["spec"][1],chi=r["spec"][2],alpha=r["spec"][3],arm=r["spec"][4],
            status=r["status"],attained=r["attained"],requested=r["requested"],points=len(v),reasons=r["reasons"],
            maximum_cp_excess=max((x["actual_minus_certificate"] for x in v),default=None),
            maximum_density_excess=max((x["density_minus_certificate"] for x in v),default=None),
            endpoint=None if not v else {k:v[-1][k] for k in ("observed_cp","observed_density_l1","density_bound","cp_bound","gap_free_bound","ratios")},
            hermite_total=None if not v else {k:profile(k) for k in v[-1]["defect_native"]["bounds"]["hermite"]},
            max_native_precompression_bond=max((x["defect_native"]["work_bond"] for x in v),default=None),
            evolution_seconds=r["evolution_seconds"],calibration_worker_peak_rss_mib=r["calibration_worker_peak_rss_mib"],native_certificate_seconds=sum(x["defect_native"]["seconds"] for x in v)))
    (OUT/"summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    (OUT/"refinement.json").write_text(json.dumps(manufactured(),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);p.add_argument("--workers",type=int,default=2)
    p.add_argument("--smoke",action="store_true");p.add_argument("--summarize",action="store_true")
    args=p.parse_args()
    if not args.summarize:
        cases=design() if not args.smoke else [design()[3],design()[7],design()[11]]
        with ProcessPoolExecutor(args.workers) as pool:
            for finished in pool.map(run_case,cases):print(finished,flush=True)
    summarize()
