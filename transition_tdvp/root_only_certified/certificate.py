"""Root-only defect observer. No independent physical propagation or scoring imports."""
from dataclasses import dataclass
from math import sqrt
from time import perf_counter
import numpy as np

from .defect_reconstruction import bernstein_defects,midpoint_subdivide,evaluate,DenseOps
from .trace_bounds import (Approx,NativeOps,as_cores,fro,local_weights,weighted,
                           markov_weight,markov_bound,block_bound)


def trace_norm(x):
    return float(np.linalg.svd(x,compute_uv=False).sum())


def _dimension_rank(d,rank):
    rank=d if rank is None else rank
    if not isinstance(rank,(int,np.integer)) or not 1<=rank<=d:
        raise ValueError("a proven positive integer rank bound is required")
    return int(rank)


def dense_product_inverse(x,mix=.12):
    d=len(x);n=(d-1).bit_length()
    if d!=2**n:raise ValueError("product option requires a qubit chain")
    rho=x@x.conj().T
    inv=np.ones((1,1))
    for j in range(n):
        core=rho.reshape(2**j,2,2**(n-j-1),2**j,2,2**(n-j-1))
        m=np.einsum("asbatb->st",core)
        eig,u=np.linalg.eigh((m+m.conj().T)/2)
        p=np.maximum(eig,0.)
        p=(1-mix)*p/p.sum()+mix/2 if p.sum() else np.array([.5,.5])
        inv=np.kron(inv,(u*p**-.5)@u.conj().T)
    return inv


def _aggregate(coefficients,ops,subdivide,bound):
    totals={}
    for method,coeff in coefficients.items():
        blocks=midpoint_subdivide(coeff,ops,subdivide)
        out={};den=len(blocks)*len(coeff)
        for block in blocks:
            for v in block:
                if v is None:continue
                norms=bound(v)
                norms["best"]=min(norms.values())
                for k,val in norms.items():out[k]=out.get(k,0.)+val/den
        totals[method]=out
    return totals


def dense_interval(x0,x1,h,generator,*,methods=("density","root","hermite"),subdivide=0,
                   rank=None,product=True,audit=False):
    start=perf_counter()
    x0,x1=np.asarray(x0),np.asarray(x1)
    if x0.ndim!=2 or x0.shape!=x1.shape or x0.shape[0]!=x0.shape[1]:
        raise ValueError("matching square Hermitian endpoints required")
    if any(np.linalg.norm(x-x.conj().T)>1e-11*max(1.,np.linalg.norm(x)) for x in (x0,x1)):
        raise ValueError("endpoint lacks Hermiticity")
    d=len(x0);rank=_dimension_rank(d,rank)
    ops=DenseOps(generator)
    coeff=bernstein_defects(x0,x1,h,ops,methods)
    inv=dense_product_inverse(x0) if product else None
    def bound(v):
        out=dict(trace=trace_norm(v),rank_fro=sqrt(rank)*np.linalg.norm(v))
        if inv is not None:out["product"]=float(np.linalg.norm(v@inv))
        return out
    bounds=_aggregate(coeff,ops,subdivide,bound)
    result=dict(density_bound=min(v["best"] for v in bounds.values()),bounds=bounds,
                fro_integral={m:v["rank_fro"]/sqrt(rank) for m,v in bounds.items()},
                root_norm=float(np.linalg.norm(x1)),work_bond=None,rank_bound=rank,arithmetic="exact-arithmetic formula in float64")
    if audit:
        # Independent high-order integration is diagnostic only.
        # Split at all certificate panel boundaries. A single Gauss rule over a
        # norm cusp straddling the boundary can overshoot the tighter panel sum.
        panels=2**subdivide
        z,w=np.polynomial.legendre.leggauss(max(12,36//panels))
        samples=[((j+(u+1)/2)/panels,float(v)/(2*panels)) for j in range(panels) for u,v in zip(z,w)]
        result["quadrature"]={mode:sum(v*trace_norm(evaluate(c,u)) for u,v in samples)
                              for mode,c in coeff.items()}
    result["seconds"]=perf_counter()-start
    return result


def native_interval(x0,x1,h,model,*,methods=("hermite",),subdivide=0,rank=None,diagonal=False,
                    work=32,product=True,odd_support=False,generator=None,generator_fro_bound=None,generator_error=0.):
    """Estimate interval upper bounds from stored numerical endpoints and the generator.

    rank is a caller-proven bound for the *exact coefficients*. odd_support=True
    additionally asserts a structurally verified odd-only diagonal sector. The caller must supply known
    diagonal TT cores, never an unaudited post-mask of an arbitrary operator.
    A custom generator accepts cores, returns approximate cores, and requires
    an induced 2->2 bound for true L and normwise operator error for its action.
    """
    start=perf_counter()
    cs,ds=as_cores(x0,diagonal),as_cores(x1,diagonal)
    if len(cs)!=model.n or len(ds)!=model.n:raise ValueError("inconsistent number of sites")
    dim=2**model.n
    if odd_support and (not diagonal or not hasattr(model,"alpha") or rank not in (None,dim//2)):
        raise ValueError("odd support requires the invariant diagonal ring sector")
    rank=_dimension_rank(dim,dim//2 if odd_support else rank)
    odd=bool(odd_support)
    ops=NativeOps(model,diagonal,work,generator=generator,generator_fro_bound=generator_fro_bound,
                  generator_error=generator_error)
    coeff=bernstein_defects(Approx(cs),Approx(ds),h,ops,methods)
    weights=local_weights(cs,diagonal,.12) if product else None
    correlated=markov_weight(cs) if product and diagonal else None
    error_allowances=[]
    def bound(v):
        allowance=sqrt(rank)*v.error
        error_allowances.append(allowance)
        out=dict(rank_fro=sqrt(rank)*fro(v.value),row_blocks=block_bound(v.value,diagonal,odd))
        if weights is not None:out["product"]=weighted(v.value,weights,diagonal,odd)
        if correlated is not None:
            ops.peak=max(ops.peak,2*max(max(a.shape[0],a.shape[2]) for a in v.value))
            out["markov"]=markov_bound(v.value,correlated,odd)
        return {k:float(n+allowance) for k,n in out.items()}
    bounds=_aggregate(coeff,ops,subdivide,bound)
    return dict(density_bound=min(v["best"] for v in bounds.values()),bounds=bounds,rank_bound=rank,
                fro_integral={m:v["rank_fro"]/sqrt(rank) for m,v in bounds.items()},
                root_norm=fro(ds),seconds=perf_counter()-start,work_bond=ops.peak,
                max_coefficient_trace_remainder=max(error_allowances,default=0.),
                generator_frobenius_operator_error=ops.action_error,unpropagated_local_discards=ops.local_discards,
                arithmetic="TT discards and generator representation included; float64 roundoff unverified")


@dataclass(frozen=True)
class CertificateState:
    time: float=0.
    density: float=0.
    cp_bound: float=None
    sign_bound: float=None
    gapped_bound: float=None

    def __post_init__(self):
        if not np.isfinite(self.time) or not np.isfinite(self.density) or self.density<0:
            raise ValueError("invalid accumulated bound")

    def propose(self,time,increment,*,negative=None,witness=None,root_lower=None,true_root_lower=None,
                rank=None,normalized=True,root_norm_upper=None):
        if not time>self.time:raise ValueError("accepted interval must advance time")
        if isinstance(increment,dict):
            if root_norm_upper is None:root_norm_upper=increment.get("root_norm")
            increment=increment["density_bound"]
        if not np.isfinite(increment) or increment<0:raise ValueError("invalid physical defect increment")
        return self._endpoint(time,self.density+increment,negative,witness,root_lower,true_root_lower,rank,normalized,root_norm_upper)

    def jump(self,increment):
        if not np.isfinite(increment) or increment<0:raise ValueError("invalid physical jump")
        # A new sign check is required on the changed endpoint.
        return CertificateState(self.time,self.density+increment)

    @staticmethod
    def _endpoint(time,density,negative,witness,low,true_low,rank,normalized,root_norm_upper):
        signs=[float(v) for v in (negative,witness) if v is not None]
        if low is not None:
            if not np.isfinite(low):raise ValueError("invalid spectral lower bound")
            if low>=0:signs.append(0.)
            elif rank is not None:
                if rank<1:raise ValueError("invalid support dimension")
                signs.append(sqrt(rank)*(-low))
        if any(v<0 or not np.isfinite(v) for v in signs):
            raise ValueError("negative-part upper bounds must be nonnegative and finite")
        if true_low is not None and (not np.isfinite(true_low) or true_low<0):
            raise ValueError("bad true root lower bound")
        if not signs:return CertificateState(time,density)
        sign=min(signs);gap=None
        if low is not None and low>=0:
            true_min=max(true_low or 0.,sqrt(max(0.,low*low-density)))
            if low+true_min>0:gap=density/(low+true_min)
        cp=2*sign+min(sqrt(density),gap if gap is not None else float("inf"))
        scale=root_norm_upper if root_norm_upper is not None else (1. if normalized else None)
        if scale is not None:
            if not np.isfinite(scale) or scale<0:raise ValueError("invalid root norm upper bound")
            cap=sqrt(1.+scale**2) if sign==0. else 1.+scale
            cp=min(cp,cap)
        return CertificateState(time,density,cp,sign,gap)

def native_witness(x,h,*,work=32,diagonal=False):
    """Certify ||X-HH†||_F with the *actual* stored, possibly complex, factor."""
    from .trace_bounds import added,rounded
    a,b=as_cores(x,diagonal),as_cores(h,diagonal)
    if len(a)!=len(b) or work<1:raise ValueError("matching chains and positive work cap required")
    product=[]
    for c in b:
        l,s,r=c.shape
        if diagonal:v=np.einsum("asb,csd->acsbd",c,c.conj(),optimize=True)
        else:
            c=c.reshape(l,2,2,r)
            v=np.einsum("aikb,cjkd->acijbd",c,c.conj(),optimize=True)
        product.append(v.reshape(l*l,s,r*r))
    stored,err=rounded(product,work)
    return fro(added([(1.,a),(-1.,stored)]))+err

def diagonal_odd_view(x):
    """Exact odd-diagonal view, plus a density-jump bound to the actual MPO.

    For two Hermitian roots X,Y, ||X²-Y²||1 <= (||X||F+||Y||F)||X-Y||F.
    This function can bridge from a general Pauli/charge storage to a cheaper
    diagonal interval observer without discarding uncharged coherences.
    """
    from ..spcg_galerkin_scaling.tensor_charge import projector
    from .trace_bounds import added
    cs=as_cores(x,False)
    parity=projector(len(cs)).tensors
    ds=[];embedded=[]
    for a,b in zip(cs,parity):
        y=np.einsum("asb,csd->acsbd",a[:,::3,:],b[:,::3,:],optimize=True)
        y=y.reshape(a.shape[0]*b.shape[0],2,a.shape[2]*b.shape[2])
        ds.append(y)
        full=np.zeros((y.shape[0],4,y.shape[2]),dtype=y.dtype)
        full[:,::3,:]=y
        embedded.append(full)
    change=fro(added([(1.,cs),(-1.,embedded)]))
    return tuple(ds),change*(fro(cs)+fro(ds))
