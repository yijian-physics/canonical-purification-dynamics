"""Charge-resolved Hermitian rounding of an arbitrary spin MPO by two local sweeps."""
import numpy as np

from factor_tdvp.tangent_solver import tn, mpo
from ..adaptive_stabilized.charge_basis import sparse_real_basis

SWAP = np.array([0, 2, 1, 3])


def projector(n):
    """P_odd as an MPO using the cumulative parity of diagonal bits."""
    out = tn.MPS(n, max_bond=2)
    core = np.zeros((2,4,2))
    core[:,0,:] = np.eye(2)
    core[:,3,:] = np.eye(2)[::-1]
    cores = [core.copy() for _ in range(n)]
    cores[0] = cores[0][:1]
    cores[-1] = cores[-1][:,:,1:]
    out.tensors = cores
    out.center = n-1
    return out


def _annotate(value):
    # Two explicitly paired paths enforce adjoint invariance, including on
    # complex inputs. The four-state automaton computes both prefix parities.
    n = value.n
    bonds = [1]+[c.shape[-1] for c in value.tensors]
    charge = [np.array([0])]
    adj = [np.array([0])]
    for b in bonds[1:-1]:
        charge.append(np.repeat(np.arange(4),2*b))
        adj.append(np.array([(SWAP[q]*2+1-branch)*b+k
                             for q in range(4) for branch in range(2) for k in range(b)]))
    charge.append(np.array([3]))
    adj.append(np.array([0]))
    cores = []
    for j,c in enumerate(value.tensors):
        l,_,r = c.shape
        site = np.zeros((len(charge[j]),4,len(charge[j+1])),complex)
        ac = c[:,SWAP,:].conj()
        for q in (range(4) if j else [0]):
            for s in range(4):
                dest=q^s
                if j+1==n and dest!=3:
                    continue
                for branch,v in enumerate((c,ac)):
                    a=0 if j==0 else (2*q+branch)*l
                    b=0 if j+1==n else (2*dest+branch)*r
                    site[a:a+l,s,b:b+r] += (.5 if j==0 else 1.)*v[:,s,:]
        cores.append(site)
    return cores,charge,adj


def _isometry(flat,qin,ain,qout,aout,cap):
    """Local column space, constrained by charge and antiunitary adjoint."""
    qrow=(qin[:,None]^np.arange(4)).ravel()
    arow=(4*ain[:,None]+SWAP).ravel()
    singles=[]
    pairs=[]
    for q in (0,3,1):
        rows=np.flatnonzero(qrow==q)
        cols=np.flatnonzero(qout==q)
        if not rows.size or not cols.size:
            continue
        part=flat[np.ix_(rows,cols)]
        if q==1:
            u,s,_=np.linalg.svd(part,full_matrices=False)
            pairs=[(w,q,rows,v) for w,v in zip(s,u.T)]
        else:
            ul=sparse_real_basis(np.searchsorted(rows,arow[rows]))
            ur=sparse_real_basis(np.searchsorted(cols,aout[cols]))
            arr=(ul.conj().T@part@ur.conj()).real
            u,s,_=np.linalg.svd(arr,full_matrices=False)
            singles.extend((w,q,rows,v) for w,v in zip(s,(ul@u).T))
    singles.sort(key=lambda rec:-rec[0])
    peak=max((rec[0] for rec in singles+pairs),default=0.)
    singles=[rec for rec in singles if rec[0]>1e-14*peak]
    pairs=[rec for rec in pairs if rec[0]>1e-14*peak]
    if not singles and not pairs:
        raise ArithmeticError("zero projected tensor")
    p=np.r_[0.,np.cumsum([v[0]**2 for v in pairs])]
    s=np.r_[0.,np.cumsum([v[0]**2 for v in singles])]
    chosen=max(range(min(len(pairs),cap//2)+1),
               key=lambda k:2*p[k]+s[min(cap-2*k,len(singles))])
    modes=[(q,rows,v) for _,q,rows,v in singles[:cap-2*chosen]]
    inverse=list(range(len(modes)))
    for _,q,rows,v in pairs[:chosen]:
        ix=len(modes)
        modes.extend(((q,rows,v),(SWAP[q],arow[rows],v.conj())))
        inverse.extend((ix+1,ix))
    if not modes:
        raise ArithmeticError("charge-paired Schmidt values do not fit cap")
    basis=np.zeros((len(qrow),len(modes)),complex)
    for i,(_,rows,v) in enumerate(modes):
        basis[rows,i]=v
    return basis,np.array([m[0] for m in modes]),np.array(inverse)


def charge_round(value,cap,normalize=False):
    """TT-SVD of P_odd herm(value) P_odd. Only local bond matrices are decomposed."""
    # Remove redundant direct-sum paths before constructing charge labels.
    compact,info=tn.compress(value,value.bond_dimension(),tolerance=1e-14)
    if info["norm_before"]==0:
        return tn.scale(projector(value.n),0.)
    cores,qs,adj=_annotate(compact)
    for j in range(value.n-1,0,-1):
        l,_,r=cores[j].shape
        flat=cores[j].transpose(2,1,0).reshape(4*r,l)
        u,qs[j],adj[j]=_isometry(flat,qs[j+1],adj[j+1],qs[j],adj[j],min(flat.shape))
        cores[j]=u.reshape(r,4,-1).transpose(2,1,0)
        cores[j-1]=cores[j-1]@(u.conj().T@flat).T
    for j in range(value.n-1):
        l,_,r=cores[j].shape
        flat=cores[j].reshape(4*l,r)
        u,qs[j+1],adj[j+1]=_isometry(flat,qs[j],adj[j],qs[j+1],adj[j+1],cap)
        cores[j]=u.reshape(l,4,-1)
        cores[j+1]=np.tensordot(u.conj().T@flat,cores[j+1],axes=1)
    length=float(np.linalg.norm(cores[-1]))
    if normalize:
        if length<=1e-14:
            raise ArithmeticError("projection removed the numerical root")
        cores[-1]/=length
    out=tn.MPS(value.n,max_bond=cap)
    out.tensors=cores
    out.center=value.n-1
    return out


def opnorm_upper(value,hermitian_row=False):
    """Bound spectral norm by sqrt(max column sum * max row sum) and Frobenius norm."""
    compact=tn.compress(value,value.bond_dimension(),tolerance=0)[0]
    rows=np.ones(1)
    cols=np.ones(1)
    for c in reversed(compact.tensors):
        entries=abs(c).reshape(c.shape[0],2,2,c.shape[-1])
        rows=(entries.sum(axis=2)@rows).max(axis=1)
        cols=(entries.sum(axis=1)@cols).max(axis=1)
    induced=rows[0] if hermitian_row else np.sqrt(rows[0])*np.sqrt(cols[0])
    return min(float(induced),tn.norm(value))


def on_support_lower(root,unit):
    # For a Hermitian matrix each eigenvalue is within ||X-cP||_op of c
    # on the known support. The Frobenius norm and row-sum bound are upper bounds.
    count=2.**(root.n-1)
    c=float(mpo.trace(root).real/count)
    d=tn.add(root,unit,beta=-c)
    return float(c-opnorm_upper(d,hermitian_row=True))


def diagonal_bounds(root):
    """Enclose every odd diagonal amplitude by parity-resolved complex interval arithmetic."""
    # Backwards propagation of rectangles enclosing each reachable suffix
    # amplitude. The bound is exact for a diagonal, deterministic charge train
    # with one virtual amplitude per parity, in its charge-resolved gauge.
    suffix={0:(np.array([1.]),np.array([1.]),np.array([0.]),np.array([0.]))}
    def multiply_interval(mat,lo,hi):
        pos=np.maximum(mat,0.)
        neg=np.minimum(mat,0.)
        return pos@lo+neg@hi,pos@hi+neg@lo
    for core in reversed(root.tensors):
        nxt={}
        for sector in (0,1):
            choices=[]
            for bit in (0,1):
                if sector^bit not in suffix: continue
                a,b,c,d=suffix[sector^bit]
                block=core[:,3*bit,:]
                ar,br=multiply_interval(block.real,a,b)
                ai,bi=multiply_interval(block.imag,a,b)
                cr,dr=multiply_interval(block.real,c,d)
                ci,di=multiply_interval(block.imag,c,d)
                choices.append((ar-di,br-ci,ai+cr,bi+dr))
            nxt[sector]=tuple((np.minimum if k%2==0 else np.maximum).reduce([row[k] for row in choices])
                              for k in range(4))
        suffix=nxt
    diag=tn.scale(root,1.)
    for core in diag.tensors:core[:,1:3,:]=0.
    off=tn.distance(root,diag)
    lo,hi,_,_=suffix[1]
    return float(lo[0]-off),float(max(abs(lo[0]),abs(hi[0]))+off)
