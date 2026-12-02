"""Trace-norm bounds and error-tracked TT arithmetic for the root-only observer."""
from dataclasses import dataclass
from functools import lru_cache
from math import prod,sqrt
import numpy as np
from factor_tdvp.tangent_solver import tn,mpo
from ..swssb import ABSORB,SCRAMBLE
from ..spcg_galerkin_scaling.tensor_channel import _term


def as_cores(x,diagonal):
    values=getattr(x,"tensors",x)
    blocks=tuple(np.asarray(a) for a in values)
    if not blocks or any(a.ndim!=3 for a in blocks):raise ValueError("expected TT cores")
    if diagonal and blocks[0].shape[1]==4:
        # The observed *diagonal* is obtained by the two matching physical indices.
        # The caller must establish the diagonal invariant; populated cross entries
        # cannot simply be omitted when claiming a certificate.
        if any(np.any(a[:,1:3,:]) for a in blocks):
            raise ValueError("supply verified diagonal cores or use the full MPO bound")
        blocks=tuple(a[:,::3,:] for a in blocks)
    if any(a.shape[1]!=(2 if diagonal else 4) for a in blocks):
        raise ValueError("incorrect local dimension")
    return blocks


def right_orthogonal(cores):
    tensors=list(cores)
    for j in range(len(tensors)-1,0,-1):
        a=tensors[j]
        q,r=np.linalg.qr(a.reshape(a.shape[0],-1).T,mode="reduced")
        tensors[j]=q.T.reshape(-1,a.shape[1],a.shape[2])
        tensors[j-1]=np.tensordot(tensors[j-1],r.T,axes=(2,0))
    return tensors


def fro(cores):
    return float(np.linalg.norm(right_orthogonal(cores)[0]))


def rounded(cores,cap):
    """Orthogonal TT-SVD with a sum of actually discarded singular norms."""
    ts=right_orthogonal(cores)
    tail=0.
    for i in range(len(ts)-1):
        a=ts[i]
        u,s,v=np.linalg.svd(a.reshape(-1,a.shape[2]),full_matrices=False)
        k=max(1,min(cap,int(np.count_nonzero(s>1e-14*s[0]))))
        tail+=np.linalg.norm(s[k:])
        ts[i]=u[:,:k].reshape(a.shape[0],a.shape[1],k)
        ts[i+1]=np.tensordot(s[:k,None]*v[:k],ts[i+1],axes=(1,0))
    return tuple(ts),float(tail)


def added(terms):
    a0=terms[0][1]
    if len(terms)==1:return (terms[0][0]*a0[0],*a0[1:])
    if len(a0)==1:return (sum(w*a[0] for w,a in terms),)
    cores=[np.concatenate([w*v[0] for w,v in terms],axis=2)]
    for j in range(1,len(a0)-1):
        parts=[v[j] for _,v in terms]
        left=sum(a.shape[0] for a in parts);right=sum(a.shape[2] for a in parts)
        c=np.zeros((left,a0[j].shape[1],right),dtype=np.result_type(*parts))
        il=ir=0
        for a in parts:
            dl,_,dr=a.shape
            c[il:il+dl,:,ir:ir+dr]=a
            il+=dl;ir+=dr
        cores.append(c)
    cores.append(np.concatenate([v[-1] for _,v in terms],axis=0))
    return tuple(cores)


def apply_train(op,cores):
    out=[]
    for w,a in zip(op,cores):
        y=np.einsum("poiq,lir->ploqr",w,a,optimize=True)
        out.append(y.reshape(w.shape[0]*a.shape[0],w.shape[1],-1))
    return out


@lru_cache(maxsize=20)
def event_generator(n,alpha):
    """Build L from known local event tables; no time-evolved physical data."""
    total=None;lost=0.
    for i in range(n):
        for sites,kernel,rate in (([(i-1)%n,i],ABSORB,1-alpha),
                                  ([(i-1)%n,i,(i+1)%n],SCRAMBLE,alpha)):
            if rate==0:continue
            v=_term(n,sites,kernel-np.eye(len(kernel))).tensors
            terms=[(rate,v)] if total is None else [(1.,total),(rate,v)]
            total,tail=rounded(added(terms),48)
            lost+=tail
    return tuple(c.reshape(c.shape[0],2,2,c.shape[-1]) for c in total),lost


@dataclass(frozen=True)
class Approx:
    value: tuple
    error: float=0.


class NativeOps:
    def __init__(self,model,diagonal,cap,*,generator=None,generator_fro_bound=None,generator_error=0.):
        if not isinstance(cap,(int,np.integer)) or cap<1:raise ValueError("positive work cap required")
        self.n=model.n;self.diagonal=diagonal;self.cap=cap;self.peak=1
        self.local_discards=0.
        if generator is not None:
            if generator_fro_bound is None or not np.isfinite(generator_fro_bound) or generator_fro_bound<0 or not np.isfinite(generator_error) or generator_error<0:
                raise ValueError("custom generator needs valid induced Frobenius bounds")
            self.action=generator
            self.action_error=generator_error
            self.lnorm=generator_fro_bound
        elif diagonal and hasattr(model,"alpha"):
            op,self.action_error=event_generator(model.n,float(model.alpha))
            self.action=lambda cs:apply_train(op,cs)
            self.lnorm=model.n*(1+sqrt(2-model.alpha))
        elif not diagonal and hasattr(model,"fermion"):
            self.action_error=0.
            self.lnorm=4*(model.n-1) if model.fermion else 8*(model.n-1)+4
            def act(cs):
                state=tn.MPS(model.n)
                state.tensors=list(cs)
                return model.mpo_rhs(state).tensors
            self.action=act
        else:raise ValueError("supply an audited generator or use coherent/diagonal SWSSB adapter")

    def round(self,cores,error):
        self.peak=max(self.peak,max(max(a.shape[0],a.shape[2]) for a in cores))
        ts,tail=rounded(cores,self.cap)
        self.local_discards+=tail
        return Approx(ts,error+tail)

    def mix(self,terms):
        return self.round(added([(w,a.value) for w,a in terms]),sum(abs(w)*a.error for w,a in terms))

    def square(self,a):
        cores=[]
        for c in a.value:
            l,s,r=c.shape
            if self.diagonal:
                v=np.einsum("asb,csd->acsbd",c,c,optimize=True)
            else:
                m=c.reshape(l,2,2,r)
                v=np.einsum("aikb,ckjd->acijbd",m,m,optimize=True)
            cores.append(v.reshape(l*l,s,r*r))
        error=a.error*(2*fro(a.value)+a.error) if a.error else 0.
        return self.round(cores,error)

    def linear(self,a):
        errors=self.lnorm*a.error
        if self.action_error:errors+=self.action_error*fro(a.value)
        return self.round(self.action(a.value),errors)


def local_weights(cores,diagonal,mix):
    """One-site normalized densities of X X† plus full-rank white noise."""
    if diagonal:
        right=[None]*(len(cores)+1);right[-1]=np.ones((1,1))
        for i in range(len(cores)-1,-1,-1):
            a=cores[i];right[i]=np.einsum("asr,bsu,ru->ab",a,a.conj(),right[i+1],optimize=True)
        left=np.ones((1,1));qs=[]
        for i,a in enumerate(cores):
            p=np.einsum("ab,asr,bsu,ru->s",left,a,a.conj(),right[i+1],optimize=True).real
            p=np.maximum(p,0)
            qs.append((1-mix)*p/p.sum()+mix/2 if p.sum() else np.full(2,.5))
            left=np.einsum("ab,asr,bsu->ru",left,a,a.conj(),optimize=True)
        return qs
    if fro(cores)==0.:return [np.eye(2)*sqrt(2.) for _ in cores]
    state=tn.MPS(len(cores));state.tensors=list(cores)
    qs=[]
    for m in mpo.one_site_marginals(state):
        s,u=np.linalg.eigh(m)
        s=np.maximum(s,0);s=(1-mix)*s/s.sum()+mix/2 if s.sum() else np.full(2,.5)
        qs.append((u*(s**-.5))@u.conj().T)
    return qs


def weighted(cores,weight,diagonal,odd):
    if diagonal:
        # Z_odd = (1 - product(1-2q_i(1)))/2.
        z=(1-prod(q[0]-q[1] for q in weight))/2 if odd else 1.
        return sqrt(max(0.,z))*fro([a/q[None,:,None]**.5 for a,q in zip(cores,weight)])
    transformed=[]
    for a,w in zip(cores,weight):
        b=np.einsum("aijb,jk->aikb",a.reshape(a.shape[0],2,2,-1),w,optimize=True)
        transformed.append(b.reshape(a.shape))
    return fro(transformed)


def markov_weight(cores,mix=.12):
    """Fit a full-support normalized Markov chain to X² nearest-neighbor marginals."""
    n=len(cores)
    q=local_weights(cores,True,mix)[0]
    right=[None]*(n+1);right[n]=np.ones((1,1))
    for i in range(n-1,-1,-1):
        a=cores[i];right[i]=np.einsum("asr,bsu,ru->ab",a,a.conj(),right[i+1],optimize=True)
    left=np.ones((1,1));qnext=[]
    for i in range(n-1):
        a,b=cores[i:i+2]
        ab=np.einsum("asr,rtv->astv",a,b,optimize=True)
        p=np.einsum("ab,astv,bstu,vu->st",left,ab,ab.conj(),right[i+2],optimize=True).real
        p=np.maximum(p,0);p=(1-mix)*p/p.sum()+mix/4 if p.sum() else np.full((2,2),.25)
        qnext.append(p/p.sum(axis=1)[:,None])
        left=np.einsum("ab,asr,bsu->ru",left,a,a.conj(),optimize=True)
    return q,qnext


def markov_bound(cores,weight,odd):
    q,trans=weight
    if len(cores)==1:return weighted(cores,[q],True,odd)
    out=[]
    c=cores[0];a=np.zeros((1,2,2*c.shape[-1]),dtype=c.dtype)
    for s in (0,1):a[:,s,s*c.shape[-1]:(s+1)*c.shape[-1]]=c[:,s,:]/sqrt(q[s])
    out.append(a)
    mass=np.diag(q)
    for i,(c,m) in enumerate(zip(cores[1:],trans)):
        l,_,r=c.shape
        a=np.zeros((2*l,2,r if i==len(trans)-1 else 2*r),dtype=c.dtype)
        nxt=np.zeros((2,2))
        for prev in (0,1):
            for s in (0,1):
                target=slice(None) if i==len(trans)-1 else slice(s*r,(s+1)*r)
                a[prev*l:(prev+1)*l,s,target]=c[:,s,:]/sqrt(m[prev,s])
                for parity in (0,1):nxt[parity^s,s]+=mass[parity,prev]*m[prev,s]
        mass=nxt;out.append(a)
    return fro(out)*sqrt(mass[1].sum() if odd else 1.)


def block_bound(cores,diagonal,odd):
    n=len(cores);k=min(2,n-1)
    if k==0:return sqrt(2**n)*fro(cores)
    # Right-orthogonalize once. After contracting each fixed row prefix, all
    # remaining right cores are isometries. Keep ket symbols on quantum columns.
    cs=right_orthogonal(cores)
    total=0.
    for prefix in range(2**k):
        piece=np.ones((1,1))
        for i in range(k):
            s=(prefix>>(k-1-i))&1
            a=cs[i][:,s:s+1,:] if diagonal else cs[i][:,2*s:2*s+2,:]
            piece=np.einsum("sl,lar->sar",piece,a).reshape(-1,a.shape[-1])
        total+=float(np.linalg.norm(piece))
    return sqrt(2**(n-k-int(odd)))*total
