"""Model-specific signed diagonal TT trajectory in the SWSSB odd sector.

This diagnostic evolves only the root. All arrays have length at most 2**N
times bond factors. No reference populations or future roots enter this module.
"""
from functools import lru_cache
import numpy as np
from scipy.sparse.linalg import expm_multiply

from ..swssb import swssb_generator


@lru_cache(maxsize=20)
def parity(n):
    d = np.arange(2**n)
    result = np.zeros_like(d)
    for j in range(n):
        result ^= (d >> j) & 1
    return result


def parity_round(x, n, chi, normalize=True):
    """TT-SVD of an odd diagonal root; both parity blocks share one bond budget."""
    remainder=x.copy().reshape(1,-1)
    remainder[:,parity(n)==0]=0
    cores=[]
    charges=np.array([0])
    for j in range(n-1):
        mat=remainder.reshape(2*len(charges),-1)
        row_labels=(charges[:,None]^np.arange(2)).ravel()
        col_labels=parity(n-1-j)
        blocks=[]
        for q in (0,1):
            rows=np.flatnonzero(row_labels==q)
            cols=np.flatnonzero(col_labels!=q)
            u,s,v=np.linalg.svd(mat[np.ix_(rows,cols)],full_matrices=False)
            blocks.append((rows,cols,u,s,v))
        weights=np.concatenate([b[3] for b in blocks])
        selected=np.argsort(-weights,kind="stable")[:chi]
        selected=selected[weights[selected]>weights.max()*1e-14]
        if selected.size==0:
            raise ValueError("no occupied component to store")
        offset=len(blocks[0][3])
        left=np.zeros((mat.shape[0],len(selected)))
        remainder=np.zeros((len(selected),mat.shape[1]))
        charges=(selected>=offset).astype(int)
        for q,(rows,cols,u,s,v) in enumerate(blocks):
            ks=np.flatnonzero(charges==q)
            idx=selected[ks]-q*offset
            left[np.ix_(rows,ks)]=u[:,idx]
            remainder[np.ix_(ks,cols)]=s[idx,None]*v[idx]
        cores.append(left.reshape(-1,2,len(selected)))
    length=np.linalg.norm(remainder)
    cores.append((remainder/length if normalize else remainder).reshape(-1,2,1))
    result=cores[0].reshape(2,-1)
    for core in cores[1:]:
        result=(result@core.reshape(core.shape[0],-1)).reshape(-1,core.shape[2])
    return result.ravel(),cores,float(length)


def project_two(x, cores, force):
    """Dense specialization of the repository's gauge-fixed two-site tangent projector."""
    n=len(cores)
    left=[np.ones((1,1))]
    for a in cores[:-1]:
        left.append((left[-1]@a.reshape(a.shape[0],-1)).reshape(-1,a.shape[2]))
    right=[None]*n+[np.ones((1,1))]
    for j in range(n-1,1,-1):
        a=cores[j]
        # Carry the right orthogonalization factor into the next core on the left.
        if j==n-1:
            carry=np.eye(a.shape[2])
        product=((a.reshape(-1,a.shape[2])@carry)@right[j+1]).reshape(a.shape[0],-1)
        qr,rr=np.linalg.qr(product.T,mode="reduced")
        right[j],carry=qr.T,rr.T
    velocity=np.zeros_like(force)
    for j in range(n-1):
        l,r=left[j],right[j+2]
        part=(l.T@force.reshape(l.shape[0],-1)).reshape(-1,r.shape[1])@r.T
        part=part.reshape(l.shape[1]*2,-1)
        if j<n-2:
            a=cores[j].reshape(l.shape[1]*2,-1)
            part-=a@(a.T@part)
        term=(part.reshape(-1,r.shape[0])@r).reshape(l.shape[1],-1)
        velocity+=(l@term).ravel()
    return velocity-x*(x@force)


def velocity(generator,x,cores,odd):
    rhs=generator@(x*x)
    valid=np.abs(x)>1e-12*np.max(np.abs(x))
    null_source=float(np.linalg.norm(rhs[~valid]))
    f=np.divide(rhs,2*x,out=np.zeros_like(rhs),where=valid)
    v=project_two(x,cores,f)
    v[~odd]=0.
    return v,null_source,float(np.linalg.norm(v))


def midpoint(generator, initial, n, chi, h, odd):
    x,cores=initial
    v,null1,norm1=velocity(generator,x,cores,odd)
    raw=x+.5*h*v
    mid,cm,_=parity_round(raw,n,chi)
    w,null2,norm2=velocity(generator,mid,cm,odd)
    raw_out=x+h*w
    out,co,_=parity_round(raw_out,n,chi)
    opening=False
    if max(null1,null2)>1e-10:
        # Confirm a change of numerical rank from the incoming, never from the midpoint.
        physical=expm_multiply(h*generator,x*x)
        physical=np.maximum(physical,0)
        oldrank=np.sum(np.abs(x)>1e-8*np.max(np.abs(x)))
        newrank=np.sum(physical>1e-16*np.max(physical))
        if newrank<=oldrank:
            return (out,co),dict(unresolved=True,null_source=max(null1,null2))
        out,co,_=parity_round(np.sqrt(physical),n,chi)
        opening=True
    return (out,co),dict(null_source=max(null1,null2),opening=opening,
                          force_norm=max(norm1,norm2),mid_negative=float(np.linalg.norm(np.minimum(mid,0))),
                          end_negative=float(np.linalg.norm(np.minimum(out,0))),
                          midpoint_retract=float(np.linalg.norm(raw-mid)),
                          endpoint_retract=float(np.linalg.norm(raw_out-out)))


def integrate(n, alpha, chi, initial_root, times, tol, *, h0=.2, hmax=.4, adaptive=True):
    """Yield root checkpoints at requested times and logs for all attempts, no scoring."""
    times=np.asarray(times,float)
    if not len(times) or times[0]!=0 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError("observation times must start at zero and increase strictly")
    if chi<1 or chi!=int(chi) or not (tol>0 and 0<h0<=hmax):
        raise ValueError("positive bond, tolerance and initial step required")
    initial_root=np.asarray(initial_root,float)
    if initial_root.shape!=(2**n,) or not np.isfinite(initial_root).all():
        raise ValueError("expected a finite diagonal spin-chain root")
    generator=swssb_generator(n,alpha)
    odd=parity(n).astype(bool)
    if generator[np.ix_(~odd,odd)].nnz and np.max(np.abs(generator[np.ix_(~odd,odd)].data))>0:
        raise ValueError("chosen support leaks under the physical generator")
    x,cores,_=parity_round(initial_root,n,chi)
    t=0.
    h=h0
    attempts=0
    yield dict(kind="observe",time=t),x
    for stop in times[1:]:
        while t<stop-2e-13:
            attempts+=1
            if attempts>4000:
                yield dict(kind="failed",time=t,reason="4000_attempt_budget"),x
                return
            step=min(h,stop-t)
            paths=[]
            coarse,a=midpoint(generator,(x,cores),n,chi,step,odd); paths.append(a)
            if adaptive:
                half,b=midpoint(generator,(x,cores),n,chi,step/2,odd)
                fine,c=midpoint(generator,half,n,chi,step/2,odd)
                paths.extend((b,c))
            else:
                fine=coarse
            discrepancy=float(np.linalg.norm(coarse[0]-fine[0]))
            retract=max(z.get("endpoint_retract",0.) for z in paths)
            nonsmooth=any(z.get("opening",False) for z in paths) or retract>max(tol,1e-7)
            estimate=discrepancy/(1 if nonsmooth else 3)
            negative=max(max(z.get("mid_negative",0.),z.get("end_negative",0.)) for z in paths)
            ok=estimate<=tol and negative<=1e-11 and all(not z.get("unresolved",False) for z in paths)
            audit=dict(kind="attempt",time=t,h=step,accepted=ok,estimate=estimate,
                       discrepancy=discrepancy,conservative=nonsmooth,negative=negative,stages=paths)
            yield audit,None
            if not ok:
                if step<=1e-5 or not adaptive:
                    yield dict(kind="failed",time=t,reason="accuracy_or_positivity_budget"),x
                    return
                h=max(1e-5,step*max(.2,min(.5,.85*(tol/max(estimate,1e-300))**(1/3))))
                continue
            x,cores=fine
            t=min(stop,t+step)
            if adaptive:
                h=min(hmax,step*max(.5,min(2,.85*(tol/max(estimate,1e-300))**(1/3))))
        yield dict(kind="observe",time=stop),x
