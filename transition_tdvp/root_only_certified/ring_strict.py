"""Transactional native ring integration with a root-only certificate as the sole time gate."""
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from .ring_native import midpoint,COMMON
from .ring_tt import uniform,positivity
from .initial_bounds import uniform_odd_initial_bound
from .certificate import CertificateState,native_interval


def evolve_strict(c,initial=None):
    epsilon=float(c.adaptive.removeprefix("strict"))
    if initial is not None:raise ValueError("strict pilot requires the exact uniform initialization")
    x=uniform(c.n);t=0.;rank=2**(c.n-1);factor=rank**-.5
    init=uniform_odd_initial_bound(x)
    ledger=CertificateState(density=init["density"],cp_bound=init["cp"])
    model=SimpleNamespace(n=c.n,alpha=c.alpha)
    h=c.h;start=perf_counter();deadline=start+c.seconds
    attempts=0;rejects=0;warm=None
    yield dict(kind="initial",t=t,observation=True,cp_upper=ledger.cp_bound,density_bound=ledger.density,initial_moments=True),x
    for stop in sorted(set([v for v in COMMON if 0<v<c.T]+[c.T])):
        while t<stop-1e-13:
            if attempts>=c.max_steps or perf_counter()>deadline:
                yield dict(kind="failed",t=t,reason="step_budget" if attempts>=c.max_steps else "wall_budget",
                           cp_upper=ledger.cp_bound,density_bound=ledger.density),x
                return
            width=min(h,stop-t)
            tri,vt,stages,reason,_,_=midpoint(x,c,width,warm,deadline)
            local=None;proposed=None;allowance=epsilon*np.sqrt((t+width)/c.T)
            if not reason:
                lo,_,_=positivity(tri,visits=c.sign_budget)
                local=native_interval(x.a,tri.a,width,model,methods=("hermite",),rank=rank,
                                      diagonal=True,odd_support=True,product=True,work=max(16,c.work))
                proposed=ledger.propose(t+width,local,root_lower=lo,
                            true_root_lower=factor*np.exp(-c.n*(t+width)/2),rank=rank)
                if proposed.cp_bound is None or proposed.cp_bound>allowance:reason="global_certificate_budget"
            row=dict(kind="attempt",index=attempts,t=t,h=width,stages=stages,accepted=not reason,
                reason=reason,allowance=allowance,cp_upper=ledger.cp_bound,density_bound=ledger.density,
                candidate_cp=proposed.cp_bound if proposed else None,local_certificate=local)
            attempts+=1
            if reason:
                yield row,x;rejects+=1
                if rejects>=9 or width<=1e-6 or reason=="wall_budget":
                    yield dict(kind="failed",t=t,cp_upper=ledger.cp_bound,density_bound=ledger.density,
                               candidate_cp=row["candidate_cp"],reason=reason),x
                    return
                h=width/2
            else:
                ledger=proposed;x=tri;warm=vt;t=ledger.time;rejects=0
                row.update(t=t,observation=abs(t-stop)<1e-12,cp_upper=ledger.cp_bound,density_bound=ledger.density,
                           root_bond=x.bond)
                yield row,x
                h=min(c.h,width*(1.5 if ledger.cp_bound<.55*allowance else 1.))
    yield dict(kind="completed",t=t,cp_upper=ledger.cp_bound,density_bound=ledger.density),x
