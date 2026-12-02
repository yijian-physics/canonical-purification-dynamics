"""A uniformized classical SWSSB channel with an explicit Frobenius truncation allowance."""
from functools import lru_cache
from math import exp,sqrt
import numpy as np
from factor_tdvp.tangent_solver import tn
from ..swssb import ABSORB,SCRAMBLE,make_swssb


def _term(n,sites,kernel):
    """One event. Delta paths factor the two/three-site table exactly, including ring wraps."""
    k=len(sites)
    axes=[v for ix in np.argsort(sites) for v in (ix,ix+k)]
    table=kernel.reshape((2,)*(2*k)).transpose(axes).reshape((4,)*k)
    order=sorted(sites)
    cores={order[0]:np.eye(4).reshape(1,4,4)}
    if k==2:
        cores[order[1]]=table.reshape(4,4,1)
    else:
        cores[order[1]]=table
        cores[order[2]]=np.eye(4).reshape(4,4,1)
    out=tn.MPS(n)
    out.tensors=[]
    rank=1
    for j in range(n):
        core=cores.get(j)
        if core is None:
            core=np.zeros((rank,4,rank))
            core[:,0,:]=core[:,3,:]=np.eye(rank)
        out.tensors.append(core)
        rank=core.shape[-1]
    out.center=n-1
    return out


@lru_cache(maxsize=16)
def reference_channel(n,alpha):
    """Return channel estimate C and ||C-C_exact||_F upper bound from all TT-SVDs."""
    total=None
    loss=0.
    for j in range(n):
        left,right=(j-1)%n,(j+1)%n
        for sites,kernel,rate in (([left,j],ABSORB,1-alpha),([left,j,right],SCRAMBLE,alpha)):
            if rate==0: continue
            term=_term(n,sites,kernel)
            summed=tn.scale(term,rate/n) if total is None else tn.add(total,term,beta=rate/n)
            total,audit=tn.compress(summed,48,tolerance=5e-15)
            loss+=audit["discarded_bound"]
    return total,float(loss)


@lru_cache(maxsize=16)
def generator_channel_defect(n,alpha):
    """Bound the previously deposited Liouville-train truncation in its population action."""
    ref,loss=reference_channel(n,alpha)
    model=make_swssb(n,alpha)
    train=tn.MPS(n)
    train.tensors=[w[:,::3,::3,:].reshape(w.shape[0],4,w.shape[-1]) for w in model._liouville_train]
    ident=tn.MPS(n)
    ident.tensors=[np.array([1.,0.,0.,1.]).reshape(1,4,1) for _ in range(n)]
    train=tn.add(ident,train,beta=1/n)
    return loss+tn.distance(ref,train)


def enlarge_legacy_bracket(n,t,alpha,metrics,defect):
    """Transfer the initial observer bounds from its numerical C to the exact event tables."""
    lam=n*t
    L=sqrt(2-alpha)
    c=2.**(-(n-1)/2)
    # ||Ctilde|| <= L+defect. Previous series-tail/retraction allowances
    # bounded with L can be enlarged, or compare the finite rounded polynomial
    # directly to exact powers with L delta_k + defect ||qtilde_k||.
    # For a truncated power series the simple exponential perturbation bound
    # is valid for the sum of all positive Poisson weights as well.
    finite_perturb=c*lam*defect*exp(lam*(L+defect-1))
    eps=metrics["compression"]*(1+defect/L)**metrics["order"]+metrics["tail"]+finite_perturb
    d=metrics["density_distance"]
    # Legacy rows were accepted only after a positive on-support certificate.
    # Refuse to retrofit a PSD bracket to any signed historical state.
    if metrics["numerical_root_lower"]<=0:
        raise ValueError("legacy signed state requires rescoring with a negative-part bound")
    fptol=1e-11
    metrics.update(empirical_cp_roundoff_allowance=fptol,positivity="on-support PSD lower bound",
                   negative_part_upper=0.,reference_channel_defect=defect,reference_frobenius_bound=eps,
                   cp_lower=max(0.,max(0.,d-eps)/(metrics["numerical_root_upper"]+metrics["reference_root_upper"])-fptol),
                   cp_upper=(d+eps)/(max(0.,metrics["numerical_root_lower"])+metrics["reference_root_lower"])+fptol)
