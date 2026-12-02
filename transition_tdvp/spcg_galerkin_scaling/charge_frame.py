"""Real two-site variation coordinates in the intersection with odd bra and ket support."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import tn
from ..projected import _COORDS,_transform
from ..exact_solver_comparison.solvers import make_frame


def _charge_action():
    # Row-major paired-site order: left multiplication by Z acts on the row bit.
    z=np.diag([1.,-1.])
    return _COORDS.conj()@np.kron(z,np.eye(2))@_COORDS.T


def _left_right(frame,local):
    prefix=[np.ones((1,1),complex)]
    for a in frame.left.tensors:
        prefix.append(np.einsum("ab,asr,st,btu->ru",prefix[-1],a.conj(),local,a,optimize=True))
    suffix=[None]*(frame.n+1)
    suffix[-1]=np.ones((1,1),complex)
    for i in range(frame.n-1,-1,-1):
        a=frame.right.tensors[i]
        suffix[i]=np.einsum("asr,st,btu,ru->ab",a.conj(),local,a,suffix[i+1],optimize=True)
    return prefix,suffix


def _charge_eigenvectors(bra):
    """Joint bra/ket parity sectors. Ket action is the conjugate in a real Hermitian gauge."""
    bra=(bra+bra.conj().T)/2
    ket=bra.conj()
    I=np.eye(len(bra))
    parts={}
    for a,b in ((1,1),(-1,-1),(1,-1)):
        P=(I+a*bra)@(I+b*ket)/4
        P=(P+P.conj().T)/2
        if a==b:
            P=P.real
        s,u=np.linalg.eigh(P)
        if np.max(np.minimum(abs(s),abs(1-s)),initial=0.)>5e-7:
            raise ValueError("numerical tangent subspace does not preserve the supplied row/column charges")
        parts[a,b]=u[:,s>.5]
    parts[-1,1]=parts[1,-1].conj()
    return parts


@dataclass
class Sector:
    start: int
    stop: int
    left: np.ndarray
    right: np.ndarray
    paired: bool

    @property
    def shape(self):
        return self.left.shape[1],self.right.shape[1]

    def put(self,v):
        z=v[self.start:self.stop]
        if self.paired:
            a,b=np.split(z,2)
            return np.sqrt(2.)*(self.left@(a+1j*b).reshape(self.shape)@self.right.T).real
        return self.left@z.reshape(self.shape)@self.right.T

    def get(self,z):
        q=(self.left.conj().T@z@self.right.conj()).ravel()
        return np.sqrt(2.)*np.r_[q.real,q.imag] if self.paired else q.real


class Space:
    """Isometric coordinates. Each two-site block keeps joint odd row and odd column parity."""
    def __init__(self,x,support="none"):
        start=perf_counter()
        if support not in ("none","odd"):
            raise ValueError("unknown tangent support")
        self.frame=make_frame(x)
        self.support=support
        self.blocks=[]
        if support=="none":
            self.dimension=self.frame.dimension
        else:
            operator=_charge_action()
            left,right=_left_right(self.frame,operator)
            # End contraction is <X|Z_row|X>.  Hermiticity gives the
            # identical column charge.  For an odd root both equal -||X||².
            if abs(left[-1][0,0].real+tn.norm(x)**2)>1e-8*max(1.,tn.norm(x)**2):
                raise ValueError("odd frame requires an odd-supported numerical coefficient")
            offset=0
            for j,q in enumerate(self.frame.complements):
                first=q.conj().T@np.kron(left[j],operator)@q
                end=j+self.frame.width
                second=np.kron(operator,right[end]) if self.frame.width==2 else right[end]
                ls,rs=_charge_eigenvectors(first),_charge_eigenvectors(second)
                parts=[]
                for a,b in ((1,1),(-1,-1),(1,-1)):
                    l,r=ls[a,b],rs[-a,-b]
                    size=l.shape[1]*r.shape[1]*(1+(a!=b))
                    if size:
                        parts.append(Sector(offset,offset+size,l,r,a!=b))
                        offset+=size
                self.blocks.append(parts)
            self.dimension=offset
        self.setup_seconds=perf_counter()-start

    def lift(self,v):
        v=np.asarray(v,dtype=float)
        if v.shape!=(self.dimension,):
            raise ValueError("unexpected coordinate shape")
        if self.support=="none": return v
        out=np.zeros(self.frame.dimension,float)
        for j,parts in enumerate(self.blocks):
            z=out[self.frame.offsets[j]:self.frame.offsets[j+1]].reshape(self.frame.shapes[j])
            for part in parts:
                z+=part.put(v)
        return out

    def restrict(self,w):
        if self.support=="none": return np.asarray(w).real
        out=np.zeros(self.dimension)
        for j,parts in enumerate(self.blocks):
            z=w[self.frame.offsets[j]:self.frame.offsets[j+1]].reshape(self.frame.shapes[j]).real
            for part in parts:
                out[part.start:part.stop]=part.get(z)
        return out

    def encode(self,value):
        return self.restrict(self.frame.encode(_transform(value,_COORDS.conj())))

    def decode(self,v):
        return _transform(self.frame.decode(self.lift(v)),_COORDS.T)

    def project(self,value):
        return self.decode(self.encode(value))


def make_space(x,support="none"):
    return Space(x,support)
