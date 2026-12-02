"""Bidirectional product contraction and numerical conditioning on an occupied support."""
from dataclasses import dataclass
import numpy as np
from factor_tdvp.tangent_solver import tn,mpo
from cp_accuracy_refinement import hermitian_round


def compact(a,tol=1e-14):
    return tn.compress(a,a.bond_dimension(),tolerance=tol)[0]


def multiply(a,b,limit=256):
    """Untruncated QR from both ends; only the center meets both environments.

    No full physical indices are introduced. The cap limits geometry before
    allocating a QR panel; exceeding it censors the calculation.
    """
    n=a.n
    if n!=b.n:raise ValueError("length mismatch")
    mid=n//2
    cores=[None]*n
    def grow(x,y,carry):
        dl,dr=x.shape[0],x.shape[-1]
        e,r=y.shape[0],y.shape[-1]
        rank=min(4*len(carry),dr*r)
        if rank>limit or len(carry)*4*dr*r>4_000_000:raise ArithmeticError("product_work_budget")
        tile=np.einsum("lac,aikb,ckjd->lijbd",carry,x.reshape(dl,2,2,dr),y.reshape(e,2,2,r),optimize=True)
        q,rmat=np.linalg.qr(tile.reshape(4*len(carry),-1),mode="reduced")
        return q.reshape(len(carry),4,-1),rmat.reshape(rank,dr,r)
    dtype=np.result_type(*[v.dtype for v in a.tensors+b.tensors])
    left=np.ones((1,1,1),dtype=dtype)
    for j in range(mid):
        cores[j],left=grow(a.tensors[j],b.tensors[j],left)
    right=np.ones((1,1,1),dtype=dtype)
    for j in range(n-1,mid,-1):
        core,right=grow(a.tensors[j].transpose(2,1,0),b.tensors[j].transpose(2,1,0),right)
        cores[j]=core.transpose(2,1,0)
    x,y=a.tensors[mid],b.tensors[mid]
    xa=x.reshape(x.shape[0],2,2,x.shape[-1])
    ya=y.reshape(y.shape[0],2,2,y.shape[-1])
    # The four-way einsum may choose a single all-indices loop.  Each
    # bounded panel here is a matrix multiplication, including the final
    # contraction against the right environment.
    if len(left)*x.shape[-1]*max(y.shape[0],y.shape[-1])>4_000_000:
        raise ArithmeticError("center_panel_budget")
    env=left.transpose(0,2,1).reshape(-1,x.shape[0])
    end=right.reshape(len(right),-1).T
    center=np.zeros((len(left),2,2,len(right)),dtype=dtype)
    for i in range(2):
        for k in range(2):
            buf=(env@xa[:,i,k,:]).reshape(len(left),y.shape[0],x.shape[-1]).transpose(0,2,1)
            for j in range(2):
                product=buf@ya[:,k,j,:]
                center[:,i,j,:]+=product.reshape(len(left),-1)@end
    cores[mid]=center.reshape(len(left),4,len(right))
    out=tn.MPS(n,max_bond=max(c.shape[2] for c in cores))
    out.tensors=cores
    out.center=mid
    return out


def identity(n):
    a=tn.MPS(n,max_bond=1)
    a.tensors=[np.eye(2).reshape(1,4,1) for _ in range(n)]
    return a


def dark_creation(n):
    creator=tn.MPS(n,max_bond=2)
    creator.tensors=[]
    for j in range(n):
        w=np.zeros((2,4,2))
        w[0,:,0]=[1,0,0,-1]
        w[1,:,1]=[1,0,0,1]
        w[0,2,1]=(-1.)**j/np.sqrt(n)
        if j==0:w=w[:1]
        if j==n-1:w=w[:,:,1:]
        creator.tensors.append(w)
    return creator


def dark_projector(n):
    creator=dark_creation(n)
    return tn.add(identity(n),multiply(creator,mpo.adjoint(creator)),beta=-1.)


@dataclass(frozen=True)
class Support:
    P:object
    dark:bool
    def projected_exact(self,y):
        return multiply(multiply(self.P,y),self.P) if self.dark else y
    def restrict(self,y):
        return compact(self.projected_exact(y)) if self.dark else y
    def leak(self,y):
        return tn.distance(y,self.projected_exact(y)) if self.dark else 0.
    def store(self,y,cap):
        return hermitian_round(self.restrict(y),cap,normalize=True)


def white_test(x,C,support,max_updates=10):
    """Positive lower bound on PXP. Float construction rechecks its final residual.

    C maps the occupied subspace into itself. Measured ||X-PXP||_F
    separately bounds the full-root negative part when PXP is positive.
    The correction is local to this proposal and returned only on acceptance.
    """
    P=support.P
    xp=support.projected_exact(x)
    leak=tn.distance(x,xp) if support.dark else 0.
    if leak>1e-9:return C,dict(ok=False,lower=None,leak=leak,reason="stored_dark_leak")
    c=support.restrict(C)
    best=-float("inf")
    for i in range(max_updates+1):
        y=multiply(multiply(mpo.adjoint(c),xp),c)
        eta=tn.distance(P,y)
        cn=tn.norm(c)
        if not np.isfinite(eta+cn) or cn<1e-20:break
        low=(1-eta)/cn**2
        best=max(best,low)
        if eta<.45 or (low>0 and i==max_updates):
            return c,dict(ok=True,lower=low,eta=eta,leak=leak,updates=i,negative_upper=leak)
        if i==max_updates:break
        # Use a reliable operator upper estimate when the Gershgorin-free
        # Frobenius residual does not place Y in the Newton convergence disk.
        if eta>=1.7:
            length=max(1.,np.sqrt(tn.norm(multiply(y,y)))*1.05)
            c=tn.scale(c,1/np.sqrt(length))
            y=tn.scale(y,1/length)
        update=tn.add(P,y,alpha=1.5,beta=-.5)
        c=compact(multiply(c,update))
    return C,dict(ok=False,lower=best if np.isfinite(best) else None,leak=leak,eta=float(eta),
                  updates=i,reason="no_positive_whitening")
