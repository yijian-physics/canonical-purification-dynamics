"""Contraction-only Sylvester solves on the two-site tangent of diagonal odd root tensors."""
import numpy as np
from time import perf_counter
from scipy.sparse.linalg import LinearOperator,lsmr
from .ring_tt import Train,add,dot,scale,had,weights,weighted,rounded,stable_norm,positivity,source,_move_right


class Frame:
    def __init__(self,x):
        self.x=x
        self.right,qr=_move_right(x.a.copy(),x.q.copy(),np.arange(2))
        self.Q=[];self.shapes=[];self.indices=[];self.mid=[];self.offsets=[0]
        for j in range(x.n-1):
            a=x.a[j]
            flat=a.reshape(-1,a.shape[-1])
            row=(x.q[j][:,None]^np.arange(2)).ravel()
            parts=[];qs=[]
            for s in (0,1):
                ix=np.flatnonzero(row==s);iy=np.flatnonzero(x.q[j+1]==s)
                if not len(ix):continue
                if j==x.n-2:
                    q=np.eye(len(ix))
                else:
                    cols=flat[np.ix_(ix,iy)]
                    q=np.linalg.qr(cols,mode="complete")[0][:,len(iy):]
                if q.shape[1]:
                    z=np.zeros((len(row),q.shape[1]));z[ix]=q
                    parts.append(z);qs.extend([s]*q.shape[1])
            u=np.concatenate(parts,axis=1) if parts else np.empty((len(row),0))
            self.Q.append(u);self.mid.append(np.asarray(qs,dtype=int))
            labels=qr[j+2]
            mask=(self.mid[-1][:,None,None]^np.arange(2)[None,:,None])==labels[None,None,:]
            self.shapes.append(mask.shape)
            inds=np.flatnonzero(mask);self.indices.append(inds);self.offsets.append(self.offsets[-1]+len(inds))
        self.dimension=self.offsets[-1]
        self.cuts=[];self.q=[]
        for j in range(x.n+1):
            bef=x.q[j] if j<=x.n-2 else []
            mid=self.mid[j-1] if 0<j<x.n else []
            aft=qr[j] if j>=2 else []
            self.cuts.append((slice(0,len(bef)),slice(len(bef),len(bef)+len(mid)),slice(len(bef)+len(mid),len(bef)+len(mid)+len(aft))))
            self.q.append(np.asarray([*bef,*mid,*aft],int))

    def decode(self,v):
        blocks=[]
        for j in range(self.x.n):
            p,m,a=self.cuts[j];pp,mm,aa=self.cuts[j+1]
            core=np.zeros((a.stop,2,aa.stop))
            if pp.stop:core[p,:,pp]=self.x.a[j]
            if a.stop>a.start:core[a,:,aa]=self.right[j]
            if j<self.x.n-1:core[p,:,mm]=self.Q[j].reshape(p.stop,2,-1)
            if 0<j<self.x.n:
                z=np.zeros(self.shapes[j-1])
                z.ravel()[self.indices[j-1]]=v[self.offsets[j-1]:self.offsets[j]]
                core[m,:,aa]=z
            blocks.append(core)
        return Train(blocks,self.q)

    def encode(self,y,ops=None):
        # Open one physical index at each end of every two-site variation.
        # Rank-one ops implement identity/product weights. K uses root TT cores.
        if ops is None:ops=[np.ones((1,2,1))]*self.x.n
        right=np.ones((1,1,1));tails={}
        for j in range(self.x.n-1,0,-1):
            w=ops[j];a=y.a[j]
            tile=np.stack([w[:,s,:]@(right@a[:,s,:].T) for s in (0,1)],axis=1)
            tails[j-1]=tile.transpose(2,3,1,0).reshape(tile.shape[2]*tile.shape[3],-1)
            if j>1:right=(self.right[j].transpose(0,2,1).reshape(self.right[j].shape[0],-1)@tile.reshape(tile.shape[0]*2,-1)).reshape(-1,tile.shape[2],tile.shape[3])
        left=np.ones((1,1,1))
        out=np.empty(self.dimension)
        for j,Q in enumerate(self.Q):
            w=ops[j];a=y.a[j]
            tile=np.stack([w[:,s,:].T@(left@a[:,s,:]) for s in (0,1)],axis=1)
            flat=tile.reshape(tile.shape[0]*2,-1)
            if Q.shape[1]:
                local=(Q.T@flat)@tails[j]
                out[self.offsets[j]:self.offsets[j+1]]=local.ravel()[self.indices[j]]
            if j<self.x.n-2:
                u=self.x.a[j].reshape(tile.shape[0]*2,-1)
                left=(u.T@flat).reshape(u.shape[-1],tile.shape[2],tile.shape[3])
        return out


def cg(action,b,metric,rtol,atol,budget,start=None):
    v=np.zeros_like(b) if start is None else start.copy()
    r=b-action(v) if start is not None else b.copy()
    goal=max(atol,rtol*np.linalg.norm(b));iterations=0
    rzlast=0.;p=None
    while np.linalg.norm(r)>goal and iterations<budget:
        z=metric(r);rz=float(r@z)
        p=z if p is None else z+rz/rzlast*p
        ap=action(p);curve=float(p@ap)
        if curve<=0 or rz<=0:break
        step=rz/curve;v+=step*p;r-=step*ap
        iterations+=1;rzlast=rz
        if iterations%36==0:r=b-action(v);p=None
    return v,iterations,float(np.linalg.norm(b-action(v)))


def jacobi(frame):
    """Environment diagonal of the positive restricted K in real charge coordinates."""
    n=frame.x.n
    env=np.ones((1,1,1))
    suffix=[None]*(n+1);suffix[n]=env
    for j in range(n-1,1,-1):
        a=frame.right[j];w=frame.x.a[j]
        env=sum(np.einsum("ai,ijk,bj,ck->abc",a[:,s,:],env,w[:,s,:],a[:,s,:],optimize=True) for s in (0,1))
        suffix[j]=env
    left=np.ones((1,1,1));diags=[]
    for j,Q in enumerate(frame.Q):
        w=frame.x.a[j]
        u=Q.reshape(left.shape[0],2,-1)
        if Q.shape[1]:
            first=sum(np.einsum("am,aib,ik,bm->mk",u[:,s,:],left,w[:,s,:],u[:,s,:],optimize=True) for s in (0,1))
            end=np.einsum("aia->ia",suffix[j+2])
            diag=np.stack([first@frame.x.a[j+1][:,s,:]@end for s in (0,1)],axis=1)
            diags.extend((2*diag).ravel()[frame.indices[j]])
        if j<n-2:
            a=frame.x.a[j]
            left=sum(np.einsum("ai,abc,bj,ck->ijk",a[:,s,:],left,w[:,s,:],a[:,s,:],optimize=True) for s in (0,1))
    d=np.array(diags)
    return 1/np.maximum(abs(d),max(1e-15,d.max()*1e-10))


def ambient(x,b,w,work,tol,budget):
    """Product-PCG in the odd MPO algebra with bounded working ranks and true residual replacement."""
    peak=b.bond
    def cut(v):
        nonlocal peak
        peak=max(peak,v.bond)
        return rounded(v,work)[0]
    r=b;v=scale(x,0.);p=None;rzlast=0.
    normb=stable_norm(b);iterations=0
    while stable_norm(r)>tol and iterations<budget:
        z=cut(weighted(r,w))
        rz=dot(r,z)
        p=z if p is None else cut(add(z,p,rz/rzlast))
        ap=cut(scale(had(x,p),2.));curve=dot(p,ap)
        if curve<=0 or rz<=0:break
        step=rz/curve
        v=cut(add(v,p,step));r=cut(add(r,ap,-step))
        rzlast=rz;iterations+=1
        if iterations%24==0:
            r=cut(add(b,had(x,v),-2.));p=None
    return v,iterations,stable_norm(add(b,had(x,v),-2.)),peak


def force(x,alpha,arm,work,rtol=1e-7,budget=120,metric="product",warm=None,guard="residual",sign_budget=96):
    start=perf_counter()
    lo,hi,visits=positivity(x,visits=sign_budget)
    if lo<=0:raise ArithmeticError("unverified_positive_occupied_range")
    b,discard,peak=source(x,alpha,work)
    f=Frame(x)
    rhs=f.encode(b);rn=np.linalg.norm(rhs)
    w=weights(x);wn=[v.reshape(1,2,1) for v in w]
    target=max(1e-13,rtol*(stable_norm(b) if arm=="A" else rn))
    if guard=="forward":target=min(target,max(1e-14,2*lo*rtol*max(rn/(2*hi),1e-8)))
    setup=perf_counter()-start
    if arm=="A":
        star,iteration,res,pk=ambient(x,b,w,work,target,budget)
        v=f.encode(star);peak=max(peak,pk)
        fullres=res+discard;pres=stable_norm(add(b,had(x,star),-2.))+discard
        raw=f.decode(v);method="ambient_product"
        true_used_res=add(b,had(x,raw),-2.)
        post_tangent_full=stable_norm(true_used_res)+discard
        post_tangent_projected=np.linalg.norm(f.encode(true_used_res))+discard
    else:
        def act(z):return 2*f.encode(f.decode(z),x.a)
        if metric=="jacobi":
            diag=jacobi(f);pre=lambda v:diag*v
        elif metric=="product":pre=lambda z:f.encode(f.decode(z),wn)
        else:pre=lambda v:v
        if metric=="lsmr":
            op=LinearOperator((f.dimension,f.dimension),matvec=act,rmatvec=act,dtype=float)
            v,_,iteration,*_=lsmr(op,rhs,atol=rtol*1e-5,btol=rtol*.5,conlim=0,maxiter=budget)
            res=float(np.linalg.norm(rhs-act(v)))
        else:
            z0=f.encode(warm) if warm is not None else None
            v,iteration,res=cg(act,rhs,pre,0.,target,budget,z0)
        raw=f.decode(v);pres=res+discard
        physical=add(b,had(x,raw),-2.);peak=max(peak,physical.bond)
        fullres=stable_norm(physical)+discard;method="projected_"+metric
        post_tangent_full=fullres;post_tangent_projected=pres
    radial=float(f.encode(x)@v)
    used=add(raw,x,-radial)
    info=dict(arm=arm,method=method,iterations=int(iteration),dimension=f.dimension,lower=lo,upper=hi,
              positivity_refinements=visits,full_residual=float(fullres),projected_residual=float(pres),
              force_residual_bound=float(res+discard),source_remainder=discard,forward_bound=(res+discard)/(2*lo),
              post_tangent_full=post_tangent_full,post_tangent_projected=post_tangent_projected,work_bond=peak,work_cap=work,force_norm=float(np.linalg.norm(v)),radial=radial,goal=target,
              velocity_norm=stable_norm(used),setup_seconds=setup,seconds=perf_counter()-start,
              converged=res+discard<=max(2e-12,target*1.02),warm=warm is not None)
    return used,info
