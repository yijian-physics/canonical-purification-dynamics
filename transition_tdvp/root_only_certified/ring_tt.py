"""Real diagonal tensor trains with coincident bra/ket parity charges on every bond."""
from dataclasses import dataclass
from contextvars import ContextVar
from functools import lru_cache
import numpy as np
from ..spcg_galerkin_scaling.tensor_channel import reference_channel


FAST_REDUCE=ContextVar("fast_odd_tt_reduce",default=False)


@dataclass
class Train:
    a: list
    q: list
    @property
    def bond(self):return max(b.shape[2] for b in self.a)
    @property
    def n(self):return len(self.a)


def uniform(n):
    q=[np.zeros(1,int)]+[np.arange(2) for _ in range(n-1)]+[np.ones(1,int)]
    a=[((l[:,None,None]^np.arange(2)[None,:,None])==r[None,None,:]).astype(float)/np.sqrt(2.) for l,r in zip(q,q[1:])]
    a[0]*=np.sqrt(2.)
    return rounded(Train(a,q),2,normalize=True)[0]


def scale(x,c):
    return Train(x.a[:-1]+[x.a[-1]*c],x.q)


def add(x,y,c=1.):
    a=[np.concatenate((x.a[0],c*y.a[0]),axis=2)]
    for l,r in zip(x.a[1:-1],y.a[1:-1]):
        b=np.zeros((l.shape[0]+r.shape[0],2,l.shape[2]+r.shape[2]))
        b[:l.shape[0],:,:l.shape[2]]=l
        b[l.shape[0]:,:,l.shape[2]:]=r
        a.append(b)
    a.append(np.concatenate((x.a[-1],y.a[-1]),axis=0))
    q=[x.q[0]]+[np.r_[l,r] for l,r in zip(x.q[1:-1],y.q[1:-1])]+[x.q[-1]]
    return Train(a,q)


def _move_right(a,q,charges):
    """Right orthogonalize independently in the two physical charge sectors."""
    fast=FAST_REDUCE.get() and max(len(labels) for labels in q)>=80
    if fast:
        # A bond wider than its left physical product can be exactly eliminated
        # by multiplication into the next tensor; no inversion or rank estimate.
        for j in range(len(a)-1):
            left,physical,right=a[j].shape
            if left*physical>=right:continue
            next_shape=a[j+1].shape
            a[j+1]=(a[j].reshape(-1,right)@a[j+1].reshape(right,-1)).reshape(-1,*next_shape[1:])
            a[j]=np.eye(left*physical).reshape(left,physical,-1)
            q[j+1]=(q[j][:,None]^charges[None,:]).ravel()
    for j in range(len(a)-1,0,-1):
        shape=a[j].shape
        incoming=q[j]
        right=(charges[:,None]^q[j+1][None,:]).ravel()
        flat=a[j].reshape(shape[0],-1)
        rows=[]; matrices=[]; blocks=[]
        for sector in (0,1):
            ix=np.flatnonzero(incoming==sector);iy=np.flatnonzero(right==sector)
            if not len(ix) or not len(iy):continue
            tile=flat[np.ix_(ix,iy)].T
            if fast and len(ix)>=len(iy):
                u,r=np.eye(len(iy)),tile
            else:u,r=np.linalg.qr(tile,mode="reduced")
            rows.extend([sector]*len(r))
            blocks.append((u.T,iy))
            matrices.append((ix,r.T))
        carry=np.zeros((shape[0],len(rows)));core=np.zeros((len(rows),flat.shape[1]))
        offset=0
        for (u,iy),(ix,r) in zip(blocks,matrices):
            cols=offset+np.arange(len(u));offset+=len(u)
            core[np.ix_(cols,iy)]=u;carry[np.ix_(ix,cols)]=r
        a[j]=core.reshape(-1,*shape[1:])
        a[j-1]=a[j-1]@carry
        q[j]=np.asarray(rows)
    return a,q


def rounded(x,cap,tol=2e-14,normalize=False,charges=None):
    symbols=np.arange(2) if charges is None else np.asarray(charges)
    a,q=_move_right(x.a.copy(),x.q.copy(),symbols)
    total=float(np.linalg.norm(a[0]))
    if total==0:return scale(x,0.),0.
    loss=0.
    for j in range(x.n-1):
        shape=a[j].shape
        row=(q[j][:,None]^symbols[None,:]).ravel()
        flat=a[j].reshape(-1,shape[-1])
        singular=[]
        for sector in (0,1):
            ix=np.flatnonzero(row==sector);iy=np.flatnonzero(q[j+1]==sector)
            if not len(ix) or not len(iy):continue
            u,s,v=np.linalg.svd(flat[np.ix_(ix,iy)],full_matrices=False)
            singular.extend((val,sector,ix,iy,u[:,k],v[k]) for k,val in enumerate(s))
        singular.sort(key=lambda r:-r[0])
        kept=max(1,min(cap,sum(r[0]>tol*total for r in singular)))
        loss+=sum(r[0]**2 for r in singular[kept:])
        left=np.zeros((len(row),kept));carry=np.zeros((kept,flat.shape[1]))
        q[j+1]=np.array([r[1] for r in singular[:kept]],int)
        for k,(s,_,ix,iy,u,v) in enumerate(singular[:kept]):
            left[ix,k]=u
            carry[k,iy]=s*v
        a[j]=left.reshape(shape[0],len(symbols),kept)
        a[j+1]=np.tensordot(carry,a[j+1],axes=1)
    if normalize:a[-1]=a[-1]/np.linalg.norm(a[-1])
    return Train(a,q),float(np.sqrt(loss))


def stable_norm(x):
    a,_=_move_right(x.a.copy(),x.q.copy(),np.arange(2))
    return float(np.linalg.norm(a[0]))


def dot(x,y):
    env=np.ones((1,1))
    for a,b in zip(x.a,y.a):env=sum(a[:,s,:].T@env@b[:,s,:] for s in (0,1))
    return float(env[0,0])


def had(x,y):
    """Pointwise multiplication preserves the common prefix charge, dropping all incompatible pairs."""
    inds=[np.where(a[:,None]==b[None,:]) for a,b in zip(x.q,y.q)]
    cores=[]
    for j,(a,b) in enumerate(zip(x.a,y.a)):
        l,i=inds[j];r,k=inds[j+1]
        cores.append(np.stack([a[:,s,:][np.ix_(l,r)]*b[:,s,:][np.ix_(i,k)] for s in (0,1)],axis=1))
    return Train(cores,[q[l] for q,(l,_) in zip(x.q,inds)])


def weights(x):
    suffix=[None]*(x.n+1);suffix[-1]=np.ones((1,1))
    for j in range(x.n-1,-1,-1):
        a=x.a[j];suffix[j]=sum(a[:,s,:]@suffix[j+1]@a[:,s,:].T for s in (0,1))
    left=np.ones((1,1));out=[]
    for j,a in enumerate(x.a):
        parts=[a[:,s,:].T@left@a[:,s,:] for s in (0,1)]
        vals=np.array([np.vdot(b,suffix[j+1]).real for b in parts])
        w=1/np.sqrt(np.maximum(1e-12,vals));out.append(w/w.max())
        left=parts[0]+parts[1]
    return out


def weighted(x,w):
    return Train([a*v[None,:,None] for a,v in zip(x.a,w)],x.q)


@lru_cache(maxsize=32)
def generator(n,alpha):
    """Compress the sum of local event tables once, retaining the contraction error allowance."""
    channel,err=reference_channel(n,float(alpha))
    symbols=np.array([0,1,1,0])
    qs=[np.array([0])]+[np.repeat(np.arange(2),a.shape[-1]) for a in channel.tensors[:-1]]+[np.array([0])]
    cores=[]
    for j,src in enumerate(channel.tensors):
        src=np.real_if_close(src).real
        a=np.zeros((len(qs[j]),4,len(qs[j+1])))
        for k in np.unique(qs[j]):
            ix=np.flatnonzero(qs[j]==k)
            for s,v in enumerate(symbols):
                iy=np.flatnonzero(qs[j+1]==(k^v))
                if len(iy):a[:,s,:][np.ix_(ix,iy)]=src[:,s,:]
        cores.append(a)
    g,loss=rounded(Train(cores,qs),64,2e-14,charges=symbols)
    return g,float(n*(err+loss))


def source(x,alpha,work):
    g,op_error=generator(x.n,alpha)
    rho,loss=rounded(had(x,x),work,1e-14)
    a=[]
    for u,v in zip(g.a,rho.a):
        w=u.reshape(u.shape[0],2,2,u.shape[2])
        out=np.einsum("poiq,lir->ploqr",w,v,optimize=True)
        a.append(out.reshape(w.shape[0]*v.shape[0],2,w.shape[-1]*v.shape[-1]))
    q=[(b[:,None]^c[None,:]).ravel() for b,c in zip(g.q,rho.q)]
    applied=scale(add(Train(a,q),rho,-1.),x.n)
    z,loss2=rounded(applied,work,1e-14)
    bound=x.n*(1+np.sqrt(2-alpha))*loss+op_error*stable_norm(rho)+loss2
    return z,float(bound),applied.bond


def _intervals(x,threshold,visits,block):
    """Bound odd entries by backward intervals plus a fixed-budget depth-first prefix refinement."""
    n=x.n
    # Block at most three sites. Unlike ranging each intermediate component
    # independently, this retains cancellations inside each fixed-size block.
    groups=[]
    for j in range(0,n,block):
        blocks=[(np.eye(len(x.q[j])),0)]
        for a in x.a[j:min(n,j+block)]:
            blocks=[(b@a[:,s,:],p^s) for b,p in blocks for s in (0,1)]
        groups.append(blocks)
    tail=[None]*(len(groups)+1)
    tail[-1]={1:(np.ones(1),np.ones(1))}
    for j in range(len(groups)-1,-1,-1):
        result={}
        for sector in (0,1):
            lows=[];highs=[]
            for b,flip in groups[j]:
                if (sector^flip) not in tail[j+1]:continue
                l,h=tail[j+1][sector^flip]
                pos=b.clip(0);neg=b-pos
                lows.append(pos@l+neg@h);highs.append(pos@h+neg@l)
            if lows:result[sector]=(np.min(lows,axis=0),np.max(highs,axis=0))
        tail[j]=result
    def limits(u,p,j):
        l,h=tail[j][p]
        pos=u.clip(0);neg=u-pos
        return float(pos@l+neg@h),float(pos@h+neg@l)
    lo,hi=limits(np.ones(1),0,0)
    stack=[(np.ones(1),0,0,lo,hi)]
    lower=float("inf");upper=0.;used=0
    while stack:
        v,p,j,l,h=stack.pop()
        if l>threshold or j==len(groups) or used>=visits:
            lower=min(lower,l);upper=max(upper,h)
            continue
        used+=1
        for b,flip in groups[j]:
            if (p^flip) not in tail[j+1]:continue
            u=v@b;ll,hh=limits(u,p^flip,j+1)
            stack.append((u,p^flip,j+1,ll,hh))
    return lower,upper,used


def positivity(x,threshold=1e-14,visits=96):
    """Validate odd entries. Optional fixed-budget larger tiles retain more cancellations."""
    lo,hi,cost=_intervals(x,threshold,min(96,visits),3)
    if lo>threshold or visits<=96:return lo,hi,cost
    if visits>=1024:
        lower,upper,used=_intervals(x,threshold,192,6)
        lo=max(lo,lower);hi=min(hi,upper);cost+=used
        if lo>threshold:return lo,hi,cost
    for rev in (False,True):
        trial=x if not rev else Train([a.transpose(2,1,0) for a in x.a[::-1]],[1-q for q in x.q[::-1]])
        lower,upper,used=_intervals(trial,threshold,visits,4)
        lo=max(lo,lower);hi=min(hi,upper);cost+=used
        if lo>threshold:break
    if lo<=threshold and visits>256:
        # At most 64 configurations per tile, independent of chain length.
        lower,upper,used=_intervals(x,threshold,visits,6)
        lo=max(lo,lower);hi=min(hi,upper);cost+=used
    return lo,hi,cost
