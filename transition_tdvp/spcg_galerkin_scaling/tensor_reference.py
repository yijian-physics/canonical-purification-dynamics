"""Independent short-time odd-ring observer using Poisson uniformization and MPO arithmetic."""
from math import exp, sqrt
import numpy as np
from scipy.stats import poisson
from factor_tdvp.tangent_solver import tn, mpo
from .tensor_channel import reference_channel
from .tensor_charge import projector, opnorm_upper, diagonal_bounds


def diagonal(a):
    copied=tn.scale(a,1.)
    for core in copied.tensors:
        core[:,1:3,:]=0.
    return copied


def _two_symbol_sum(a,b,weight):
    """Direct sum for site alphabets restricted to the two physical diagonal symbols."""
    out=tn.MPS(a.n)
    out.center=a.n-1
    out.tensors=[np.concatenate((a.tensors[0],weight*b.tensors[0]),axis=2)]
    for p,q in zip(a.tensors[1:-1],b.tensors[1:-1]):
        c=np.zeros((p.shape[0]+q.shape[0],2,p.shape[2]+q.shape[2]),dtype=np.result_type(p,q,weight))
        c[:p.shape[0],:,:p.shape[2]]=p
        c[p.shape[0]:,:,p.shape[2]:]=q
        out.tensors.append(c)
    out.tensors.append(np.concatenate((a.tensors[-1],b.tensors[-1]),axis=0))
    return out


def _round_diagonal(value,cap):
    value.move_center(0)
    lost=0.
    for j in range(value.n-1):
        a=value.tensors[j]
        u,s,v=np.linalg.svd(a.reshape(-1,a.shape[2]),full_matrices=False)
        keep=max(1,min(cap,np.count_nonzero(s>1e-13*s[0])))
        lost+=np.linalg.norm(s[keep:])
        value.tensors[j]=u[:,:keep].reshape(a.shape[0],2,keep)
        value.tensors[j+1]=np.tensordot(s[:keep,None]*v[:keep],value.tensors[j+1],axes=1)
    value.center=value.n-1
    return value,lost


def uniformized_grid(model,grid,cap=12,tail_rtol=1e-12):
    """Independent Poisson sums sharing transition powers across observation times."""
    n,alpha=model.n,model.alpha
    c=2.**(-(n-1)/2)
    length=sqrt(2-alpha)
    # The exact classical sector of the generator has only two site symbols.
    q=tn.scale(projector(n),c*c)
    q.tensors=[a[:,::3,:].copy() for a in q.tensors]
    channel,channel_error=reference_channel(n,alpha)
    blocks=[w.reshape(w.shape[0],2,2,w.shape[-1]) for w in channel.tensors]
    total=[]; coeff=[]; tails=[]; errors=[]; orders=[]
    for t in grid:
        lam=n*t
        k=0
        def remainder(j):return c*exp(lam*(length-1))*poisson.sf(j,lam*length)
        while remainder(k)>c*tail_rtol:k+=1
        orders.append(k)
        tails.append(float(remainder(k)))
        coeff.append(exp(-lam))
        total.append(tn.scale(q,coeff[-1]))
        errors.append(0.)
    err_q=0.
    for k in range(1,1+max(orders,default=0)):
        action=tn.MPS(n)
        action.center=n-1
        action.tensors=[]
        for w,a in zip(blocks,q.tensors):
            core=np.einsum("poiq,lir->ploqr",w,a,optimize=True)
            action.tensors.append(core.reshape(w.shape[0]*a.shape[0],2,w.shape[-1]*a.shape[-1]))
        err_q=length*err_q+channel_error*tn.norm(q)
        q,loss=_round_diagonal(action,cap)
        err_q+=loss
        for i,t in enumerate(grid):
            if k>orders[i]: continue
            coeff[i]*=n*t/k
            total[i],loss=_round_diagonal(_two_symbol_sum(total[i],q,coeff[i]),cap)
            errors[i]+=abs(coeff[i])*err_q+loss
    result=[]
    for a,k,tail,err in zip(total,orders,tails,errors):
        mapped=[]
        for site in a.tensors:
            core=np.zeros((site.shape[0],4,site.shape[-1]),dtype=site.dtype)
            core[:,::3,:]=site
            mapped.append(core)
        a.tensors=mapped
        result.append((a,dict(order=k,cap=cap,tail=tail,compression=err,reference_channel_defect=channel_error,reference_frobenius_bound=tail+err)))
    return result


def uniformized(model,t,cap=12,tail_rtol=1e-12):
    return uniformized_grid(model,[t],cap,tail_rtol)[0]


def ring_score(model,t,x,low,reference=None,cap=12,witness=None):
    """Bracket root error on the known odd support, including signed or uncertified roots."""
    ref,rec=reference if reference is not None else uniformized(model,t,cap)
    d=tn.distance(mpo.multiply(x,x),ref)
    eps=rec["reference_frobenius_bound"]
    c=2.**(-(model.n-1)/2)
    l_ref=c*exp(-model.n*t/2)
    u_ref=c*exp((1-model.alpha)*model.n*t/2)
    ux=min(opnorm_upper(x),diagonal_bounds(x)[1])
    # For signed/uncertified X, first compare |X| to the reference. The two
    # roots have identical squares and ||X-|X|||_F = 2 ||X_-||_F.
    low=None if low is None or not np.isfinite(low) else low
    neg=tn.norm(x)
    if low is not None:
        neg=min(neg,np.sqrt(2.**(x.n-1))*max(0.,-low))
    if witness is not None:
        neg=min(neg,tn.distance(x,mpo.multiply(witness,mpo.adjoint(witness))))
    floor=max(0.,low) if low is not None else 0.
    fptol=1e-11
    return dict(**rec,density_distance=d,cp_lower=max(0.,max(0.,d-eps)/(ux+u_ref)-fptol),
                cp_upper=(d+eps)/(floor+l_ref)+2*neg+fptol,reference_root_lower=l_ref,
                reference_root_upper=u_ref,numerical_root_lower=low,numerical_root_upper=ux,
                positivity="on-support PSD lower bound" if low is not None and low>=0. else "absolute-root triangle",
                negative_part_upper=neg,empirical_cp_roundoff_allowance=fptol)


def population_score(x,p):
    """Independent exponential population oracle, observer only on small systems."""
    y=np.ones((1,1))
    for core in x.tensors:
        y=np.einsum("ia,asb->isb",y,core[:,[0,3],:],optimize=True).reshape(-1,core.shape[-1])
    off=tn.distance(x,diagonal(x))
    return float(np.hypot(np.linalg.norm(y[:,0]-np.sqrt(np.maximum(0.,p))),off))
