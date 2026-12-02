"""Finite-chain canonical-root scoring and parity-resolved TT-SVD controls."""
from functools import cached_property, lru_cache

import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from ..evolution import psd_root
from ..swssb import SWSSBModel
from ..coherent import OpenFermionChain, _spin_at, _CREATE


def herm(a):
    return (a + a.conj().T) / 2


@lru_cache(maxsize=16)
def odd_mask(n):
    return np.array([bin(k).count("1") % 2 == 1 for k in range(2**n)])


def _size(x):
    if x.ndim != 2 or x.shape[0] != x.shape[1] or x.shape[0] < 2:
        raise ValueError("expected a square spin-chain operator")
    n = x.shape[0].bit_length()-1
    if 2**n != x.shape[0]:
        raise ValueError("spin dimension must be a power of two")
    return n


def sector_metrics(x):
    """Sector weight of XX† and root support before normalizing (also works on a force)."""
    x = np.asarray(x)
    odd = odd_mask(_size(x))
    norm = np.linalg.norm(x)
    rows = np.linalg.norm(x[~odd, :])
    cross = np.linalg.norm(x[np.ix_(odd, ~odd)])
    return dict(even_weight=float((rows/norm)**2) if norm else None,
                even_row_norm=float(rows), odd_support_defect=float(np.hypot(rows,cross)),
                offdiagonal_norm=float(np.linalg.norm(x - np.diag(np.diagonal(x)))))


def parity_retract(x, chi, *, normalize=True):
    """Diagonal odd-sector TT-SVD with one common bond budget across both charge blocks.

    Left bond charge is the parity of the already absorbed bits. At each cut the
    two allowed prefix/suffix blocks are decomposed separately, then their singular
    values compete globally for the chi slots. Zeros on forbidden charge paths are exact.
    """
    x = np.asarray(x)
    n = _size(x)
    if not isinstance(chi, (int,np.integer)) or chi < 1:
        raise ValueError("positive integer chi required")
    if np.linalg.norm(x-herm(x)) > 1e-10 * max(np.linalg.norm(x),1.):
        raise ValueError("expected Hermitian root")
    d = np.diag(x).real.copy()
    d[~odd_mask(n)] = 0.
    norm = np.linalg.norm(d)
    if norm <= 64*np.finfo(float).eps * np.linalg.norm(x):
        raise ValueError("no resolvable diagonal odd-sector component")
    block = d.reshape(1,-1)
    charges = np.array([0])
    train = tn.MPS(n, max_bond=int(chi))
    train.tensors = []
    for cut in range(1, n):
        flat = block.reshape(2*len(charges), -1)
        row_charge = np.bitwise_xor(charges[:,None], np.arange(2)).ravel()
        right_charge = odd_mask(n-cut).astype(int)
        sectors, candidates = {}, []
        for charge in (0,1):
            rows = np.flatnonzero(row_charge == charge)
            cols = np.flatnonzero(right_charge == (1-charge))
            if not len(rows) or not len(cols):
                continue
            u,s,vh = np.linalg.svd(flat[np.ix_(rows,cols)], full_matrices=False)
            sectors[charge] = rows,cols,u,s,vh
            candidates.extend((float(weight),charge,j) for j,weight in enumerate(s))
        weights = sorted(candidates,key=lambda k:-k[0])
        selected = [k for k in weights[:chi] if k[0] > 1e-14*weights[0][0]]
        rank=len(selected)
        left = np.zeros((len(row_charge),rank))
        block = np.zeros((rank,flat.shape[1]))
        for k,(_,q,j) in enumerate(selected):
            rows,cols,u,s,vh=sectors[q]
            left[rows,k] = u[:,j]
            block[k,cols] = s[j]*vh[j]
        core = np.zeros((len(charges),4,rank))
        core[:,[0,3],:] = left.reshape(len(charges),2,rank)
        train.tensors.append(core)
        charges=np.array([q for _,q,_ in selected])
    core=np.zeros((len(charges),4,1))
    core[:,[0,3],0]=block.reshape(len(charges),2)
    compressed_norm=np.linalg.norm(core)
    if normalize:
        core/=compressed_norm
    train.tensors.append(core)
    train.center=n-1
    represented=matrix(train)
    return train, dict(bond=int(train.bond_dimension()), odd_diagonal_norm_before=float(norm),
                       compressed_norm_before_normalization=float(compressed_norm),
                       change_norm=float(np.linalg.norm(represented-x)), **sector_metrics(represented))


def _spectrum_and_ttsvd(root, n, chi):
    diagonal = np.array_equal(root,np.diag(np.diag(root)))
    # For diagonal roots each local symbol is 00 or 11. The other local basis
    # states contribute only zero singular values, for both TT-SVD and spectra.
    if diagonal:
        vector=np.diagonal(root)
        local_dim=2
    else:
        vector=tn.to_interleaved(root,n)
        local_dim=4
    cuts=[]
    for cut in range(1,n):
        values=np.linalg.svd(vector.reshape(local_dim**cut,-1),compute_uv=False)
        cuts.append(dict(cut=cut,singular_values=values.tolist(),
                         implicit_extra_zeros=4**min(cut,n-cut)-len(values),
                         discarded_tail=float(np.linalg.norm(values[chi:]))))
    product=vector.reshape(1,-1)
    cores=[]
    for cut in range(n-1):
        u,s,vh=np.linalg.svd(product.reshape(-1,local_dim**(n-cut-1)),full_matrices=False)
        r=min(chi,len(s))
        cores.append(u[:,:r].reshape(product.shape[0],local_dim,r))
        product=s[:r,None]*vh[:r,:]
    compressed=product.reshape(product.shape[0],local_dim)
    for core in reversed(cores):
        compressed=np.tensordot(core,compressed,axes=([-1],[0]))
    compressed=compressed.reshape(-1)
    length=float(np.linalg.norm(compressed))
    return dict(schmidt_cuts=cuts,chi_error_floor=max((s["discarded_tail"] for s in cuts),default=0.),
                tt_svd_error=float(np.linalg.norm(compressed-vector)),
                normalized_tt_svd_error=float(np.linalg.norm(compressed/length-vector)))


class Scorer:
    """Each instance caches physical references across the stages of a model/grid."""
    def __init__(self,model,chi):
        self.model=model
        self.chi=chi
        self._ref={}
        self._repr={}
        self._obs={}

    def reference(self,t):
        t=float(t)
        if t not in self._ref:
            rho=self.model.reference(t)
            if isinstance(self.model,SWSSBModel):
                root=np.diag(np.sqrt(np.maximum(np.diag(rho).real,0)))
            elif hasattr(self.model,'reference_root'):
                root=self.model.reference_root(t)
            else:
                root=psd_root(rho)
            self._ref[t]=rho,root
        return self._ref[t]

    def representation(self,t):
        t=float(t)
        if t not in self._repr:
            self._repr[t]=_spectrum_and_ttsvd(self.reference(t)[1],self.model.n,self.chi)
        return self._repr[t]

    @cached_property
    def dark_number(self):
        n=self.model.n
        creation=sum(((-1.)**j/np.sqrt(n))*_spin_at(n,j,_CREATE,True) for j in range(n))
        return (creation @ creation.conj().T).toarray()

    def score(self,t,x,h=None):
        t=float(t)
        x=np.asarray(x)
        rho_ref,root=self.reference(t)
        rho=herm(x@x.conj().T)
        trace=float(np.trace(rho).real)
        if trace<=0:
            raise ValueError("cannot score physical observables of zero root")
        a=herm(x)
        eig,v=np.linalg.eigh(a)
        minus=(v*np.maximum(-eig,0.))@v.conj().T
        absolute=a+2*minus
        negative=float(np.linalg.norm(np.minimum(eig,0)))
        cp=float(np.linalg.norm(x-root))
        abserr=float(np.linalg.norm(absolute-root))
        sign=float(4*np.vdot(minus,root).real)
        diff=rho-rho_ref
        witness=None if h is None else float(np.linalg.norm(x-h@h.conj().T))
        if t not in self._obs:
            self._obs[t]=self.model.observables(rho_ref)
        obs=self.model.observables(rho/trace)
        exact=self._obs[t]
        rep=self.representation(t)
        metrics=dict(cp_error=cp,abs_error=abserr,density_trace_error=float(np.sum(abs(np.linalg.eigvalsh(diff)))),
                     density_fro_error=float(np.linalg.norm(diff)),trace_drift=trace-1,
                     min_eigenvalue=float(eig[0]),negative_norm=negative,hermiticity=float(np.linalg.norm(x-x.conj().T)),
                     witness_distance=witness,witness_bound_slack=None if witness is None else witness-negative,
                     sign_contribution=sign,sign_identity_residual=float(cp*cp-abserr*abserr-sign),
                     absolute_move_identity_residual=float(np.linalg.norm(x-absolute)-2*negative),
                     observed=obs,reference=exact,chi_error_floor=rep["chi_error_floor"],
                     tt_svd_error=rep["tt_svd_error"],normalized_tt_svd_error=rep["normalized_tt_svd_error"],
                     cmi_error_max=max((abs(obs["cmi"][k]-val) for k,val in exact["cmi"].items()),default=0.))
        if isinstance(self.model,SWSSBModel):
            odd=odd_mask(self.model.n)
            kept=np.zeros_like(x)
            kept[np.ix_(odd,odd)]=x[np.ix_(odd,odd)]
            length=float(np.linalg.norm(kept))
            justified=length>64*np.finfo(float).eps*np.linalg.norm(x)
            metrics.update(sector_metrics(x),rho_offdiagonal_norm=float(np.linalg.norm(rho-np.diag(np.diag(rho)))),
                           parity_retained_norm=length,parity_projection_resolved=bool(justified),
                           parity_projected_cp_error=float(np.linalg.norm(kept/length-root)) if justified else None)
        elif isinstance(self.model,OpenFermionChain):
            metrics.update(dark_weight=float(np.trace(self.dark_number @ rho).real/trace),
                           dark_root_defect=float(np.linalg.norm(self.dark_number@x)))
        return metrics


@lru_cache(maxsize=12)
def _charge_and_adjoint(n):
    """XOR of bra/ket bits and bra/ket swap for a sequence of n paired sites."""
    labels=np.arange(4**n)
    charges=np.zeros_like(labels)
    adjoint=np.zeros_like(labels)
    for j in range(n):
        local=(labels>>(2*j))&3
        charges^=local
        adjoint|=((local>>1)|((local&1)<<1))<<(2*j)
    return charges,adjoint


def _real_basis(conjugate):
    """Orthonormal coordinates fixed by permutation followed by conjugation."""
    size=len(conjugate)
    basis=np.zeros((size,size),complex)
    k=0
    for i,j in enumerate(conjugate):
        if i==j:
            basis[i,k]=1.
            k+=1
        elif i<j:
            basis[[i,j],k]=1/np.sqrt(2.)
            basis[[i,j],k+1]=[1j/np.sqrt(2.),-1j/np.sqrt(2.)]
            k+=2
    return basis


def odd_operator_retract(x,chi,*,normalize=True,real_basis=_real_basis):
    """Hermitian TT-SVD of P_odd X P_odd, retaining allowed coherences at bond chi.

    Bra and ket prefix parities are separate virtual charges. Adjoint maps
    charge 01 to 10. Their singular directions are retained in pairs, while
    00 and 11 use Hermitian real bases. This preserves adjoint symmetry under
    a cut through degenerate singular values as well as exact odd support.
    """
    x=np.asarray(x)
    n=_size(x)
    if not isinstance(chi,(int,np.integer)) or chi<1:
        raise ValueError("positive integer chi required")
    if np.linalg.norm(x-herm(x))>1e-10*max(1.,np.linalg.norm(x)):
        raise ValueError("expected Hermitian root")
    p=odd_mask(n)
    candidate=np.zeros_like(x)
    candidate[np.ix_(p,p)]=herm(x)[np.ix_(p,p)]
    if np.linalg.norm(candidate)<=64*np.finfo(float).eps*np.linalg.norm(x):
        raise ValueError("no resolvable odd-sector component")
    block=tn.to_interleaved(candidate,n).reshape(1,-1)
    charges=np.array([0])
    adjoint=np.array([0])
    train=tn.MPS(n,max_bond=chi)
    train.tensors=[]
    for cut in range(1,n):
        flat=block.reshape(len(charges)*4,-1)
        row_charge=np.bitwise_xor(charges[:,None],np.arange(4)).ravel()
        row_swap=(4*adjoint[:,None]+np.array([0,2,1,3])).ravel()
        col_charge,col_swap=_charge_and_adjoint(n-cut)
        singles=[]
        pairs=[]
        for q in (0,3,1):
            rows=np.flatnonzero(row_charge==q)
            cols=np.flatnonzero(col_charge==(3^q))
            if not len(rows) or not len(cols):
                continue
            part=flat[np.ix_(rows,cols)]
            if q==1:
                u,s,_=np.linalg.svd(part,full_matrices=False)
                pairs=[(weight,rows,u[:,i]) for i,weight in enumerate(s)]
            else:
                left_basis=real_basis(np.searchsorted(rows,row_swap[rows]))
                right_basis=real_basis(np.searchsorted(cols,col_swap[cols]))
                real_data=(left_basis.conj().T@part@right_basis.conj()).real
                u,s,_=np.linalg.svd(real_data,full_matrices=False)
                fixed=left_basis@u
                singles.extend((weight,q,rows,fixed[:,i]) for i,weight in enumerate(s))
        singles.sort(key=lambda a:-a[0])
        scale=max([z[0] for z in singles+pairs], default=0.)
        singles=[z for z in singles if z[0]>1e-14*scale]
        pairs=[z for z in pairs if z[0]>1e-14*scale]
        # At a fixed number of retained conjugate pairs, the optimal allocation
        # uses the largest remaining self-conjugate singular values.
        best_pairs=max(range(min(len(pairs),chi//2)+1),key=lambda k:
            2*sum(z[0]**2 for z in pairs[:k])+sum(z[0]**2 for z in singles[:chi-2*k]))
        modes=[]
        new_adjoint=[]
        new_charges=[]
        for _,q,rows,u in singles[:chi-2*best_pairs]:
            new_adjoint.append(len(modes))
            new_charges.append(q)
            modes.append((rows,u))
        for _,rows,u in pairs[:best_pairs]:
            k=len(modes)
            new_adjoint.extend((k+1,k))
            new_charges.extend((1,2))
            modes.extend(((rows,u),(row_swap[rows],u.conj())))
        if not modes:
            raise ValueError("bond cap cannot retain a conjugate pair")
        left=np.zeros((len(row_charge),len(modes)),complex)
        for j,(rows,u) in enumerate(modes):
            left[rows,j]=u
        train.tensors.append(left.reshape(len(charges),4,len(modes)))
        block=left.conj().T@flat
        charges=np.array(new_charges)
        adjoint=np.array(new_adjoint)
    core=block.reshape(len(charges),4,1)
    length=np.linalg.norm(core)
    train.tensors.append(core/length if normalize else core)
    train.center=n-1
    represented=matrix(train)
    return train,dict(bond=int(train.bond_dimension()),odd_norm_before=float(np.linalg.norm(candidate)),
                      compressed_norm_before_normalization=float(length),change_norm=float(np.linalg.norm(x-represented)),
                      hermiticity=float(np.linalg.norm(represented-represented.conj().T)),**sector_metrics(represented))
